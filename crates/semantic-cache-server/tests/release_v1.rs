//! Testes determinísticos de consistência da release v1.0.0 (PR 100/100).

use semantic_cache_server::build_info;

#[test]
fn release_v1_versions_changelog_and_notes_are_consistent() {
    let root_toml = include_str!("../../../Cargo.toml");
    let server_toml = include_str!("../../../crates/semantic-cache-server/Cargo.toml");
    let changelog = include_str!("../../../CHANGELOG.md");
    let notes = include_str!("../../../docs/releases/v1.0.0.md");

    assert!(
        root_toml.contains("version = \"1.0.0\""),
        "Cargo.toml raiz deve ser 1.0.0"
    );
    assert!(
        server_toml.contains("version = \"1.0.0\""),
        "server Cargo.toml deve ser 1.0.0"
    );
    assert_eq!(env!("CARGO_PKG_VERSION"), "1.0.0");
    assert!(build_info::version_line().contains("1.0.0"));

    assert!(changelog.contains("## [1.0.0]"));
    assert!(changelog.contains("100 PRs"));
    assert!(notes.contains("v1.0.0"));
    assert!(notes.contains("100 PRs"));
    assert!(notes.contains("git tag -a v1.0.0"));
}
