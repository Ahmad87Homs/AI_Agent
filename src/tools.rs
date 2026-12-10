use std::path::{Path, PathBuf};

use serde_json::{Value, json};

const MAX_READ_CHARS: usize = 4_000;
const MAX_LIST_ENTRIES: usize = 200;

/// Where tool calls are allowed to read files from.
#[derive(Debug, Clone)]
pub struct ToolContext {
    pub workspace: PathBuf,
}

impl ToolContext {
    pub fn new(workspace: impl Into<PathBuf>) -> Self {
        Self {
            workspace: workspace.into(),
        }
    }
}

/// Tool schemas sent to the model in Ollama's `tools` field.
pub fn definitions() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "current_time",
                "description": "Get the current local date and time as an RFC 3339 string.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "list_files",
                "description": "List the files and directories in a directory inside the workspace. Directory names end with a slash.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Directory to list, relative to the workspace root. Defaults to the root."
                        }
                    },
                    "required": []
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a text file from inside the workspace. Large files are truncated.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "File to read, relative to the workspace root or absolute inside it."
                        }
                    },
                    "required": ["path"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create or overwrite a text file inside the workspace. Missing parent directories are created.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "File to write, relative to the workspace root or absolute inside it."
                        },
                        "content": {
                            "type": "string",
                            "description": "Full text content to write to the file."
                        }
                    },
                    "required": ["path", "content"]
                }
            }
        }),
    ]
}

/// Execute a tool call by name. Errors are strings so they can be
/// fed back to the model as tool output.
pub fn dispatch(ctx: &ToolContext, name: &str, arguments: &Value) -> Result<String, String> {
    let args = arguments_object(arguments)?;
    match name {
        "current_time" => Ok(chrono::Local::now().to_rfc3339()),
        "list_files" => {
            let path = args.get("path").and_then(Value::as_str).unwrap_or(".");
            let dir = resolve_within(&ctx.workspace, path)?;
            list_dir(&dir)
        }
        "read_file" => {
            let path = args
                .get("path")
                .and_then(Value::as_str)
                .ok_or_else(|| "missing required argument: path".to_string())?;
            let file = resolve_within(&ctx.workspace, path)?;
            read_text(&file)
        }
        "write_file" => {
            let path = args
                .get("path")
                .and_then(Value::as_str)
                .ok_or_else(|| "missing required argument: path".to_string())?;
            let content = args
                .get("content")
                .and_then(Value::as_str)
                .ok_or_else(|| "missing required argument: content".to_string())?;
            let file = resolve_for_write(&ctx.workspace, path)?;
            std::fs::write(&file, content)
                .map_err(|err| format!("cannot write {path}: {err}"))?;
            Ok(format!("wrote {} bytes to {path}", content.len()))
        }
        other => Err(format!("unknown tool: {other}")),
    }
}

/// Models sometimes send arguments as a JSON object and sometimes as a
/// JSON-encoded string, so accept both shapes.
fn arguments_object(arguments: &Value) -> Result<serde_json::Map<String, Value>, String> {
    match arguments {
        Value::Null => Ok(Default::default()),
        Value::Object(map) => Ok(map.clone()),
        Value::String(raw) => {
            let parsed: Value = serde_json::from_str(raw)
                .map_err(|err| format!("tool arguments are not valid JSON: {err}"))?;
            parsed
                .as_object()
                .cloned()
                .ok_or_else(|| "tool arguments must be a JSON object".to_string())
        }
        _ => Err("tool arguments must be a JSON object".to_string()),
    }
}

/// Canonicalize the requested path and make sure it stays inside the
/// workspace, so the model cannot read anything else on the machine.
fn resolve_within(root: &Path, requested: &str) -> Result<PathBuf, String> {
    let root = root
        .canonicalize()
        .map_err(|err| format!("workspace {} is not accessible: {err}", root.display()))?;
    let candidate = if Path::new(requested).is_absolute() {
        PathBuf::from(requested)
    } else {
        root.join(requested)
    };
    let resolved = candidate
        .canonicalize()
        .map_err(|err| format!("cannot resolve {requested}: {err}"))?;
    if !resolved.starts_with(&root) {
        return Err(format!("path {requested} is outside the workspace"));
    }
    Ok(resolved)
}

/// Resolve a path that may not exist yet. Parent directories are
/// created only after the deepest existing ancestor is verified to be
/// inside the workspace, and the final parent is re-checked after
/// creation to catch symlinks that point elsewhere.
fn resolve_for_write(root: &Path, requested: &str) -> Result<PathBuf, String> {
    let root = std::path::absolute(root)
        .map_err(|err| format!("cannot resolve workspace {}: {err}", root.display()))?;
    let root = normalize(&root);
    let root_canon = root
        .canonicalize()
        .map_err(|err| format!("workspace {} is not accessible: {err}", root.display()))?;

    let requested_path = Path::new(requested);
    let candidate = if requested_path.is_absolute() {
        std::path::absolute(requested_path)
    } else {
        std::path::absolute(root.join(requested_path))
    }
    .map_err(|err| format!("cannot resolve {requested}: {err}"))?;
    let candidate = normalize(&candidate);

    if !candidate.starts_with(&root) {
        return Err(format!("path {requested} is outside the workspace"));
    }

    if candidate.exists() {
        let resolved = candidate
            .canonicalize()
            .map_err(|err| format!("cannot resolve {requested}: {err}"))?;
        if !resolved.starts_with(&root_canon) {
            return Err(format!("path {requested} is outside the workspace"));
        }
        if resolved.is_dir() {
            return Err(format!("{requested} is a directory, not a file"));
        }
        return Ok(resolved);
    }

    let file_name = candidate
        .file_name()
        .ok_or_else(|| format!("invalid file path: {requested}"))?
        .to_owned();
    let parent = candidate
        .parent()
        .ok_or_else(|| format!("invalid file path: {requested}"))?;

    let mut existing_ancestor = parent;
    while !existing_ancestor.exists() {
        existing_ancestor = existing_ancestor
            .parent()
            .ok_or_else(|| format!("invalid file path: {requested}"))?;
    }
    let ancestor = existing_ancestor
        .canonicalize()
        .map_err(|err| format!("cannot resolve {requested}: {err}"))?;
    if !ancestor.starts_with(&root_canon) {
        return Err(format!("path {requested} is outside the workspace"));
    }

    std::fs::create_dir_all(parent)
        .map_err(|err| format!("cannot create directories for {requested}: {err}"))?;
    let parent = parent
        .canonicalize()
        .map_err(|err| format!("cannot resolve {requested}: {err}"))?;
    if !parent.starts_with(&root_canon) {
        return Err(format!("path {requested} is outside the workspace"));
    }
    Ok(parent.join(file_name))
}

/// Remove `.` and `..` components without touching the filesystem.
fn normalize(path: &Path) -> PathBuf {
    use std::path::Component;

    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    normalized.push("..");
                }
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

fn list_dir(dir: &Path) -> Result<String, String> {    let entries =
        std::fs::read_dir(dir).map_err(|err| format!("cannot list {}: {err}", dir.display()))?;
    let mut lines = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|err| format!("cannot read directory entry: {err}"))?;
        let mut name = entry.file_name().to_string_lossy().into_owned();
        if entry.file_type().map(|kind| kind.is_dir()).unwrap_or(false) {
            name.push('/');
        }
        lines.push(name);
    }
    lines.sort();
    if lines.is_empty() {
        return Ok("(empty directory)".to_string());
    }
    if lines.len() > MAX_LIST_ENTRIES {
        lines.truncate(MAX_LIST_ENTRIES);
        lines.push("...(truncated)".to_string());
    }
    Ok(lines.join("\n"))
}

fn read_text(path: &Path) -> Result<String, String> {
    let content = std::fs::read_to_string(path)
        .map_err(|err| format!("cannot read {}: {err}", path.display()))?;
    if content.chars().count() > MAX_READ_CHARS {
        let truncated: String = content.chars().take(MAX_READ_CHARS).collect();
        Ok(format!("{truncated}\n...[truncated]"))
    } else {
        Ok(content)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    struct Fixture {
        root: tempfile::TempDir,
        ctx: ToolContext,
    }

    fn fixture() -> Fixture {
        let root = tempfile::tempdir().unwrap();
        let workspace = root.path().join("workspace");
        std::fs::create_dir_all(workspace.join("sub")).unwrap();
        std::fs::write(workspace.join("hello.txt"), "hello from rust").unwrap();
        std::fs::write(workspace.join("sub").join("nested.txt"), "nested").unwrap();
        Fixture {
            root,
            ctx: ToolContext::new(workspace),
        }
    }

    #[test]
    fn definitions_expose_every_tool() {
        let defs = definitions();
        let names: Vec<&str> = defs
            .iter()
            .map(|d| d["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            vec!["current_time", "list_files", "read_file", "write_file"]
        );

        for def in defs {
            assert_eq!(def["type"], "function");
            assert!(
                def["function"]["description"].as_str().unwrap().len() > 10,
                "description should explain the tool"
            );
            assert_eq!(def["function"]["parameters"]["type"], "object");
        }
    }

    #[test]
    fn current_time_returns_rfc3339() {
        let f = fixture();
        let out = dispatch(&f.ctx, "current_time", &json!({})).unwrap();
        chrono::DateTime::parse_from_rfc3339(out.trim()).expect("RFC 3339 timestamp");
    }

    #[test]
    fn read_file_reads_relative_path() {
        let f = fixture();
        let out = dispatch(&f.ctx, "read_file", &json!({ "path": "hello.txt" })).unwrap();
        assert_eq!(out, "hello from rust");
    }

    #[test]
    fn read_file_reads_absolute_path_inside_workspace() {
        let f = fixture();
        let absolute = f.ctx.workspace.join("sub/nested.txt");
        let out = dispatch(
            &f.ctx,
            "read_file",
            &json!({ "path": absolute.to_string_lossy() }),
        )
        .unwrap();
        assert_eq!(out, "nested");
    }

    #[test]
    fn read_file_rejects_paths_outside_workspace() {
        let f = fixture();
        std::fs::write(f.root.path().join("secret.txt"), "secret").unwrap();
        let err = dispatch(&f.ctx, "read_file", &json!({ "path": "../secret.txt" })).unwrap_err();
        assert!(err.contains("outside"), "unexpected error: {err}");
    }

    #[test]
    fn read_file_requires_path_argument() {
        let f = fixture();
        let err = dispatch(&f.ctx, "read_file", &json!({})).unwrap_err();
        assert!(
            err.to_lowercase().contains("path"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn read_file_truncates_long_content() {
        let f = fixture();
        std::fs::write(f.ctx.workspace.join("big.txt"), "a".repeat(10_000)).unwrap();
        let out = dispatch(&f.ctx, "read_file", &json!({ "path": "big.txt" })).unwrap();
        assert!(out.ends_with("[truncated]"), "output should be truncated");
        assert!(
            out.chars().count() < 5_000,
            "output should be limited in size"
        );
    }

    #[test]
    fn list_files_reports_entries_and_directories() {
        let f = fixture();
        let out = dispatch(&f.ctx, "list_files", &json!({})).unwrap();
        assert!(out.contains("hello.txt"), "listing: {out}");
        assert!(
            out.contains("sub/"),
            "directories should end with a slash: {out}"
        );
    }

    #[test]
    fn list_files_can_target_a_subdirectory() {
        let f = fixture();
        let out = dispatch(&f.ctx, "list_files", &json!({ "path": "sub" })).unwrap();
        assert_eq!(out, "nested.txt");
    }

    #[test]
    fn unknown_tool_is_an_error() {
        let f = fixture();
        let err = dispatch(&f.ctx, "launch_rocket", &json!({})).unwrap_err();
        assert!(err.contains("launch_rocket"), "unexpected error: {err}");
    }

    #[test]
    fn arguments_may_be_json_encoded_string() {
        let f = fixture();
        let out = dispatch(&f.ctx, "read_file", &json!("{\"path\":\"hello.txt\"}")).unwrap();
        assert_eq!(out, "hello from rust");
    }

    #[test]
    fn write_file_creates_a_new_file() {
        let f = fixture();
        let out = dispatch(
            &f.ctx,
            "write_file",
            &json!({ "path": "new.txt", "content": "fresh content" }),
        )
        .unwrap();
        assert!(out.contains("wrote"), "unexpected result: {out}");
        assert_eq!(
            std::fs::read_to_string(f.ctx.workspace.join("new.txt")).unwrap(),
            "fresh content"
        );
    }

    #[test]
    fn write_file_creates_missing_parent_directories() {
        let f = fixture();
        dispatch(
            &f.ctx,
            "write_file",
            &json!({ "path": "a/b/c.txt", "content": "nested" }),
        )
        .unwrap();
        assert_eq!(
            std::fs::read_to_string(f.ctx.workspace.join("a/b/c.txt")).unwrap(),
            "nested"
        );
    }

    #[test]
    fn write_file_overwrites_an_existing_file() {
        let f = fixture();
        dispatch(
            &f.ctx,
            "write_file",
            &json!({ "path": "hello.txt", "content": "replaced" }),
        )
        .unwrap();
        assert_eq!(
            std::fs::read_to_string(f.ctx.workspace.join("hello.txt")).unwrap(),
            "replaced"
        );
    }

    #[test]
    fn write_file_rejects_paths_outside_workspace() {
        let f = fixture();
        let err = dispatch(
            &f.ctx,
            "write_file",
            &json!({ "path": "../escape.txt", "content": "nope" }),
        )
        .unwrap_err();
        assert!(err.contains("outside"), "unexpected error: {err}");
        assert!(
            !f.root.path().join("escape.txt").exists(),
            "nothing may be created outside the workspace"
        );
    }

    #[test]
    fn write_file_requires_path_and_content() {
        let f = fixture();
        let err = dispatch(&f.ctx, "write_file", &json!({ "content": "x" })).unwrap_err();
        assert!(err.to_lowercase().contains("path"), "unexpected error: {err}");
        let err = dispatch(&f.ctx, "write_file", &json!({ "path": "x.txt" })).unwrap_err();
        assert!(
            err.to_lowercase().contains("content"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn write_file_round_trips_unicode_content() {
        let f = fixture();
        dispatch(
            &f.ctx,
            "write_file",
            &json!({ "path": "unicode.txt", "content": "héllo 世界" }),
        )
        .unwrap();
        let out = dispatch(&f.ctx, "read_file", &json!({ "path": "unicode.txt" })).unwrap();
        assert_eq!(out, "héllo 世界");
    }
}
