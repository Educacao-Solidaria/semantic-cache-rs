//! Testes da CLI unificada (standalone, daemon, pid-file, subcomandos e códigos de saída, PR 92/100).

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::Command;

use semantic_cache_server::cli::{
    parse_args, Command as CliCmd, PidFileGuard, ServeArgs, ServeMode,
};

fn parse(s: &str) -> Result<CliCmd, String> {
    let args = std::iter::once("semantic-cache-server".to_owned())
        .chain(s.split_whitespace().map(str::to_owned));
    parse_args(args)
}

#[test]
fn parses_standalone_daemon_ping_and_subcommands() {
    assert_eq!(parse("").unwrap(), CliCmd::Serve(ServeArgs::default()));
    assert_eq!(parse("--help").unwrap(), CliCmd::Help);
    assert_eq!(parse("-V").unwrap(), CliCmd::Version);
    assert_eq!(parse("admin indexes").unwrap(), CliCmd::Subcommand("admin"));
    assert_eq!(
        parse("export --dim 384").unwrap(),
        CliCmd::Subcommand("export")
    );
    assert_eq!(
        parse("import --input -").unwrap(),
        CliCmd::Subcommand("import")
    );
    assert_eq!(
        parse("eval-accuracy").unwrap(),
        CliCmd::Subcommand("eval-accuracy")
    );

    let daemon = parse("serve --daemon --pid-file /tmp/s.pid --config /tmp/c.toml --socket /tmp/s.sock --http-addr 127.0.0.1:9099").unwrap();
    assert_eq!(
        daemon,
        CliCmd::Serve(ServeArgs {
            mode: ServeMode::Daemon,
            pid_file: Some(PathBuf::from("/tmp/s.pid")),
            config_path: Some(PathBuf::from("/tmp/c.toml")),
            socket_path: Some(PathBuf::from("/tmp/s.sock")),
            http_addr: Some("127.0.0.1:9099".parse::<SocketAddr>().unwrap()),
            mcp_stdio: false,
        })
    );

    assert!(matches!(
        parse("--ping --socket /tmp/p.sock").unwrap(),
        CliCmd::Ping(_)
    ));
    assert!(parse("unknown-sub").is_err());
    assert!(parse("serve --unknown").is_err());
    assert!(parse("serve --http-addr bad").is_err());
    assert!(parse("--pid-file").is_err());
}

#[test]
fn load_config_applies_cli_overrides_and_pid_guard_cleans_up() {
    let dir = std::env::temp_dir().join(format!("scs-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cfg_path = dir.join("cfg.toml");
    let pid_path = dir.join("run/server.pid");
    std::fs::write(&cfg_path, "[cache]\nmax_capacity = 42\n").unwrap();

    let args = ServeArgs {
        config_path: Some(cfg_path),
        socket_path: Some(PathBuf::from("/tmp/override.sock")),
        http_addr: Some("127.0.0.1:8123".parse().unwrap()),
        ..ServeArgs::default()
    };
    let cfg = args.load_config().unwrap();
    assert_eq!(cfg.cache.max_capacity, 42);
    assert_eq!(cfg.ipc.socket_path, PathBuf::from("/tmp/override.sock"));
    assert!(cfg.http.enabled && cfg.http.listen.port() == 8123);

    {
        let _guard = PidFileGuard::create(&pid_path).unwrap();
        assert_eq!(
            std::fs::read_to_string(&pid_path).unwrap().trim(),
            std::process::id().to_string()
        );
    }
    assert!(!pid_path.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn binary_help_version_and_exit_codes() {
    let bin = env!("CARGO_BIN_EXE_semantic-cache-server");
    let help = Command::new(bin).arg("--help").output().unwrap();
    assert!(help.status.success() && String::from_utf8(help.stdout).unwrap().contains("--daemon"));
    let ver = Command::new(bin).arg("--version").output().unwrap();
    assert!(ver.status.success());
    assert_eq!(
        Command::new(bin)
            .arg("badcmd")
            .output()
            .unwrap()
            .status
            .code(),
        Some(2)
    );
    assert_eq!(
        Command::new(bin)
            .args(["serve", "--bad"])
            .output()
            .unwrap()
            .status
            .code(),
        Some(2)
    );
}
