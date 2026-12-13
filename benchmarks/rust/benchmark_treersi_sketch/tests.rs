use super::*;

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| (*s).to_owned()).collect()
}

fn field<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let prefix = format!("{key}=");
    line.split_whitespace()
        .find_map(|token| token.strip_prefix(prefix.as_str()))
}

#[test]
fn small_matrix_emits_every_record_with_environment() {
    let config = parse_args(args(&[
        "--nodes",
        "6",
        "--chis",
        "4",
        "--dtypes",
        "f64,c64",
        "--threads",
        "1",
        "--warmup",
        "0",
        "--reps",
        "2",
    ]))
    .expect("valid arguments")
    .expect("not --help");
    let host = HostInfo::detect("benchmark_treersi_sketch --nodes 6 --chis 4");
    let mut sink = Sink::capture();
    run(&config, &host, &mut sink).expect("smoke run succeeds");

    let kinds = sink
        .lines
        .iter()
        .filter_map(|line| field(line, "record"))
        .collect::<Vec<_>>();
    let mut expected = vec!["config"];
    for _ in ["f64", "c64"] {
        expected.push("rsi_total");
        if cfg!(feature = "treersi-phase-timing") {
            expected.push("rsi_phases");
        }
        expected.push("edge_components");
    }
    assert_eq!(kinds, expected);

    let totals = sink
        .lines
        .iter()
        .filter(|line| field(line, "record") == Some("rsi_total"))
        .collect::<Vec<_>>();
    assert_eq!(field(totals[0], "dtype"), Some("f64"));
    assert_eq!(field(totals[1], "dtype"), Some("c64"));
    for line in &sink.lines {
        for key in [
            "host",
            "cpu_model",
            "nproc",
            "governor",
            "boost",
            "smt_control",
            "rustc",
            "commit",
            "dirty",
            "features",
            "command",
        ] {
            assert!(
                line.contains(&format!(" {key}=")),
                "{key} missing in {line}"
            );
        }
    }
    for line in totals {
        assert_eq!(field(line, "k"), Some("7"));
        assert_eq!(field(line, "max_rank"), Some("4"));
        assert_eq!(field(line, "reps"), Some("2"));
        assert_eq!(field(line, "warmup"), Some("0"));
        assert!(field(line, "freq_ticks").is_some());
    }
}

#[cfg(feature = "treersi-phase-timing")]
#[test]
fn phase_record_attributes_every_phase() {
    let config = parse_args(args(&[
        "--nodes",
        "6",
        "--chis",
        "4",
        "--dtypes",
        "f64",
        "--threads",
        "1",
        "--warmup",
        "0",
        "--reps",
        "1",
        "--skip-components",
    ]))
    .expect("valid arguments")
    .expect("not --help");
    let host = HostInfo::detect("test");
    let mut sink = Sink::capture();
    run(&config, &host, &mut sink).expect("smoke run succeeds");
    let phases = sink
        .lines
        .iter()
        .find(|line| field(line, "record") == Some("rsi_phases"))
        .expect("phase record");
    for phase in Phase::ALL {
        assert!(field(phases, &format!("{}_s", phase.name())).is_some());
    }
    // Five non-root edges on a 6-site chain: one rank decision each.
    assert_eq!(field(phases, "row_id_calls"), Some("5"));
    assert_eq!(field(phases, "publish_calls"), Some("1"));
    let sketch_pct: f64 = field(phases, "sketch_pct_median")
        .expect("sketch share")
        .parse()
        .expect("number");
    assert!((0.0..=100.0).contains(&sketch_pct));
}

#[test]
fn parse_args_handles_help_and_rejects_bad_input() {
    assert!(parse_args(args(&["--help"]))
        .expect("help parses")
        .is_none());
    assert!(parse_args(args(&["--reps", "0"])).is_err());
    assert!(parse_args(args(&["--chis", "1"])).is_err());
    assert!(parse_args(args(&["--dtypes", "f32"])).is_err());
    assert!(parse_args(args(&["--bogus"])).is_err());
    let config = parse_args(args(&["--threads", "1,1,2", "--append"]))
        .expect("valid")
        .expect("not help");
    assert_eq!(config.threads, vec![1, 2]);
    assert!(config.append);
    let defaults = parse_args(args(&[])).expect("valid").expect("not help");
    assert_eq!((defaults.warmup, defaults.reps), (1, 3));
}

#[test]
fn command_line_quotes_each_argument() {
    assert_eq!(
        command_line(args(&[
            "bench",
            "--chis",
            "4096",
            "--output",
            "/tmp/a b.log"
        ])),
        "bench --chis 4096 --output \"/tmp/a b.log\""
    );
}

#[test]
fn stats_and_quote_are_exact() {
    assert_eq!(stats(&[3.0, 1.0, 2.0]), (2.0, 1.0, 3.0));
    assert_eq!(stats(&[4.0, 1.0, 2.0, 3.0]), (2.5, 1.0, 4.0));
    assert_eq!(quote("plain"), "plain");
    assert_eq!(quote("AMD Ryzen"), "\"AMD Ryzen\"");
    assert_eq!(quote("a=\"b\""), "\"a=\\\"b\\\"\"");
    assert_eq!(quote(""), "\"\"");
}

#[test]
fn freq_fields_separate_busiest_core_from_idle_cores() {
    let ticks = vec![
        vec![600_000, 2_970_000],
        vec![610_000, 2_960_000],
        vec![3_000_000],
    ];
    assert_eq!(
        freq_fields(&ticks),
        "freq_khz_all_min=600000 freq_khz_all_max=3000000 freq_khz_busiest_min=2960000 \
         freq_khz_busiest_median=2970000 freq_khz_busiest_max=3000000 freq_ticks=3"
    );
    assert!(freq_fields(&[]).ends_with("freq_ticks=0"));
}

#[test]
fn output_is_truncated_unless_append() {
    let path = std::env::temp_dir().join(format!(
        "treersi-sketch-sink-{}-{:?}.log",
        std::process::id(),
        std::thread::current().id()
    ));
    let path_str = path.to_str().expect("utf-8 temp path");
    for (append, expected) in [(false, "one\n"), (false, "one\n"), (true, "one\none\n")] {
        let mut sink = Sink::new(Some(path_str), append).expect("open sink");
        sink.to_stdout = false;
        sink.emit("one").expect("write");
        drop(sink);
        assert_eq!(std::fs::read_to_string(&path).expect("read back"), expected);
    }
    std::fs::remove_file(&path).expect("remove temp file");
}
