//! Default CPU-pool precedence: the setter, then the Rayon environment, then
//! serial. The implicit default starts no pool; a caller opts in to threads.
//!
//! Each scenario runs in a fresh process because the first [`CpuBackend::new`]
//! fixes the process-wide default. Environment variables are set on the child
//! command (`RAYON_NUM_THREADS` is read before the pool is built), and Rayon's
//! own `RAYON_RS_NUM_CPUS` fallback is cleared in the baseline child.

use std::process::{Command, Output};

use tensor4all_tensorbackend::CpuBackend;

const CHILD: &str = "T4A_CPU_THREADS_CHILD";
const EXPECT: &str = "T4A_CPU_THREADS_EXPECT";

/// The test process's live threads, including the caller and any pool worker.
#[cfg(target_os = "linux")]
fn thread_count() -> usize {
    std::fs::read_dir("/proc/self/task")
        .map(|entries| entries.count())
        .unwrap_or(0)
}

/// Run one scenario in a fresh test process.
fn child(scenario: &str, environment: &[(&str, &str)]) -> Output {
    let mut command = Command::new(std::env::current_exe().expect("the test binary"));
    command
        .args(["--exact", "cpu_threads_child", "--nocapture"])
        .env(CHILD, scenario)
        .env_remove("RAYON_NUM_THREADS")
        .env_remove("RAYON_RS_NUM_CPUS");
    for (key, value) in environment {
        command.env(key, value);
    }
    let output = command.output().expect("the child test process starts");
    assert!(
        output.status.success(),
        "scenario {scenario:?} failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

/// The child-side assertions. Without [`CHILD`] this is an ordinary passing
/// test; [`child`] selects one scenario in a fresh process.
#[test]
fn cpu_threads_child() {
    let Ok(scenario) = std::env::var(CHILD) else {
        return;
    };
    match scenario.as_str() {
        "setter" => {
            // The setter, not the inherited RAYON_NUM_THREADS=2, fixes the count.
            tensor4all_tensorbackend::set_default_cpu_threads(
                std::num::NonZeroUsize::new(3).expect("three workers"),
            )
            .expect("the first configuration wins");
            assert_eq!(CpuBackend::new().num_threads(), 3);
        }
        "env" => {
            let expected: usize = std::env::var(EXPECT)
                .expect("the parent passes the expected count")
                .parse()
                .expect("the expected count is a number");
            let backend = CpuBackend::new();
            assert_eq!(backend.num_threads(), expected);
            // A resolved count above one starts that many pool workers; one
            // stays serial and records none.
            assert_eq!(
                backend.worker_cpus().len(),
                if expected > 1 { expected } else { 0 }
            );
        }
        "default" => {
            #[cfg(target_os = "linux")]
            let before = thread_count();
            let backend = CpuBackend::new();
            assert_eq!(backend.num_threads(), 1, "the implicit default is serial");
            assert!(
                backend.worker_cpus().is_empty(),
                "a serial backend records no pool workers"
            );
            #[cfg(target_os = "linux")]
            {
                // Give any pool worker time to appear before counting.
                std::thread::sleep(std::time::Duration::from_millis(50));
                assert_eq!(
                    thread_count(),
                    before,
                    "the implicit default starts no worker threads"
                );
            }
        }
        other => panic!("unknown child scenario {other:?}"),
    }
}

/// `set_default_cpu_threads` wins over `RAYON_NUM_THREADS`.
#[test]
fn setter_wins_over_rayon_num_threads() {
    child("setter", &[("RAYON_NUM_THREADS", "2")]);
}

/// `RAYON_NUM_THREADS` is the caller's opt-in and keeps the requested count.
#[cfg(target_os = "linux")]
#[test]
fn rayon_num_threads_opts_into_the_requested_count() {
    // One resolves to the serial engine, three to a pool. The environment
    // overrides the serial default either way.
    for expected in ["1", "3"] {
        child(
            "env",
            &[("RAYON_NUM_THREADS", expected), (EXPECT, expected)],
        );
    }
}

/// With neither variable set, the default is serial and starts no worker.
#[test]
fn without_configuration_the_default_is_serial() {
    child("default", &[]);
}

/// Rayon's own handling of zero or malformed values is left in place: both
/// fall back to the serial platform default instead of opting in to a pool.
#[test]
fn invalid_rayon_num_threads_uses_the_serial_default() {
    child("default", &[("RAYON_NUM_THREADS", "0")]);
    child("default", &[("RAYON_NUM_THREADS", "not-a-number")]);
}
