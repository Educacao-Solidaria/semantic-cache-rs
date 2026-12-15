//! Parser CLI unificado para operação standalone, daemon e subcomandos (PR 92/100).
//! Preserva a inicialização sem argumentos (`serve` standalone para Docker
//! `ENTRYPOINT`), `--ping`, `--mcp-stdio` e os subcomandos `admin`, `export`,
//! `import` e `eval-accuracy`.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use crate::config::{Config, ConfigError, CONFIG_PATH_VAR};

/// Ajuda principal da CLI.
pub const HELP: &str = "\
semantic-cache-server — motor de cache semântico em Rust

USO:
  semantic-cache-server [serve] [OPÇÕES]
  semantic-cache-server <SUBCOMANDO> [ARGS...]

MODOS E OPÇÕES (serve):
  --standalone           Modo foreground padrão
  --daemon               Modo daemon (requer ou aceita --pid-file)
  --pid-file <CAMINHO>   Grava o PID do processo e remove ao encerrar
  -c, --config <CAMINHO> Caminho do arquivo TOML de configuração
  --socket <CAMINHO>     Sobrescreve o socket IPC / named pipe
  --http-addr <ADDR>     Habilita a API HTTP e define o endereço (HOST:PORTA)
  --ping                 Sonda o socket IPC (HEALTHCHECK)
  --mcp-stdio            Executa o servidor MCP sobre stdin/stdout
  -h, --help             Exibe esta ajuda
  -V, --version          Exibe a versão

SUBCOMANDOS:
  admin                  Consulta /admin/indexes, /stats e /health
  export                 Exporta entradas do sled em NDJSON
  import                 Importa entradas NDJSON para o sled
  eval-accuracy          Avalia falsos positivos e recomenda threshold";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ServeMode {
    #[default]
    Standalone,
    Daemon,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ServeArgs {
    pub mode: ServeMode,
    pub pid_file: Option<PathBuf>,
    pub config_path: Option<PathBuf>,
    pub socket_path: Option<PathBuf>,
    pub http_addr: Option<SocketAddr>,
    pub mcp_stdio: bool,
}

impl ServeArgs {
    /// Carrega [`Config`] aplicando `--config`, `--socket` e `--http-addr`.
    ///
    /// # Errors
    /// [`ConfigError`] se o arquivo, ambiente ou validação falhar.
    pub fn load_config(&self) -> Result<Config, ConfigError> {
        let cfg_override = self
            .config_path
            .as_ref()
            .and_then(|p| p.to_str())
            .map(str::to_owned);
        let mut cfg = Config::load_with(|var| {
            if var == CONFIG_PATH_VAR {
                if let Some(ref p) = cfg_override {
                    return Some(p.clone());
                }
            }
            std::env::var(var).ok()
        })?;
        if let Some(sock) = &self.socket_path {
            cfg.ipc.socket_path.clone_from(sock);
        }
        if let Some(addr) = self.http_addr {
            cfg.http.enabled = true;
            cfg.http.listen = addr;
        }
        Ok(cfg)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    Help,
    Version,
    Ping(ServeArgs),
    Serve(ServeArgs),
    Subcommand(&'static str),
}

/// Interpreta os argumentos CLI completos (incluindo `argv[0]` ignorado).
///
/// # Errors
/// Retorna mensagem descritiva para flag desconhecida, valor ausente ou inválido.
pub fn parse_args<I: IntoIterator<Item = String>>(args: I) -> Result<Command, String> {
    let mut it = args.into_iter().skip(1).peekable();
    let Some(first) = it.peek().map(String::as_str) else {
        return Ok(Command::Serve(ServeArgs::default()));
    };
    match first {
        "-h" | "--help" | "help" => return Ok(Command::Help),
        "-V" | "--version" => return Ok(Command::Version),
        "admin" => return Ok(Command::Subcommand("admin")),
        "export" => return Ok(Command::Subcommand("export")),
        "import" => return Ok(Command::Subcommand("import")),
        "eval-accuracy" => return Ok(Command::Subcommand("eval-accuracy")),
        "serve" => {
            it.next();
        }
        s if !s.starts_with('-') => return Err(format!("subcomando desconhecido: {s}")),
        _ => {}
    }

    let mut s = ServeArgs::default();
    let mut is_ping = false;
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(Command::Help),
            "-V" | "--version" => return Ok(Command::Version),
            "--standalone" => s.mode = ServeMode::Standalone,
            "--daemon" => s.mode = ServeMode::Daemon,
            "--mcp-stdio" => s.mcp_stdio = true,
            "--ping" => is_ping = true,
            "--pid-file" => s.pid_file = Some(PathBuf::from(next_val(&mut it, "--pid-file")?)),
            "-c" | "--config" => {
                s.config_path = Some(PathBuf::from(next_val(&mut it, "--config")?));
            }
            "--socket" => s.socket_path = Some(PathBuf::from(next_val(&mut it, "--socket")?)),
            "--http-addr" => {
                let raw = next_val(&mut it, "--http-addr")?;
                let addr: SocketAddr = raw
                    .parse()
                    .map_err(|_| format!("--http-addr inválido: {raw}"))?;
                s.http_addr = Some(addr);
            }
            other => return Err(format!("opção desconhecida: {other}")),
        }
    }
    if is_ping {
        return Ok(Command::Ping(s));
    }
    Ok(Command::Serve(s))
}

fn next_val<I: Iterator<Item = String>>(it: &mut I, flag: &str) -> Result<String, String> {
    it.next().ok_or_else(|| format!("{flag} sem valor"))
}

/// Grava o PID do processo em arquivo e remove ao ser descartado.
#[derive(Debug)]
pub struct PidFileGuard(PathBuf);

impl PidFileGuard {
    /// # Errors
    /// Erro de escrita no sistema de arquivos.
    pub fn create(path: &Path) -> std::io::Result<Self> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, format!("{}\n", std::process::id()))?;
        Ok(Self(path.to_path_buf()))
    }
}

impl Drop for PidFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
