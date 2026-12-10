use std::process::Command;

fn agent() -> Command {
    Command::new(env!("CARGO_BIN_EXE_ai-agent-rust"))
}

#[test]
fn help_flag_prints_usage() {
    let output = agent().arg("--help").output().unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Usage"), "stdout: {stdout}");
    assert!(stdout.contains("--model"), "stdout: {stdout}");
}

#[test]
fn unknown_option_exits_with_an_error() {
    let output = agent().arg("--bogus").output().unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("unknown option"), "stderr: {stderr}");
}
