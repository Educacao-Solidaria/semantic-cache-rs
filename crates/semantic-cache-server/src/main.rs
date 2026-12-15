use std::error::Error;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;

use axum::Router;
use semantic_cache_server::memory::MemoryBudget;
use semantic_cache_server::persistence::SledStore;
use semantic_cache_server::{alloc, build_info, config::Config, http, logging};
use tokio::net::TcpListener;
use tracing::{error, info, info_span, warn, Instrument};

#[tokio::main]
async fn main() -> ExitCode {
    use semantic_cache_server::cli::{self, Command, PidFileGuard};

    let serve_args = match cli::parse_args(std::env::args()) {
        Ok(Command::Help) => {
            println!("{}", cli::HELP);
            return ExitCode::SUCCESS;
        }
        Ok(Command::Version) => {
            println!("{}", build_info::version_line());
            return ExitCode::SUCCESS;
        }
        Ok(Command::Subcommand("admin")) => return admin().await,
        Ok(Command::Subcommand(s @ ("export" | "import"))) => {
            return semantic_cache_server::export_import::run_cli(s);
        }
        Ok(Command::Subcommand("eval-accuracy")) => {
            return semantic_cache_server::eval_accuracy::run_cli();
        }
        Ok(Command::Subcommand(_)) => return ExitCode::from(2),
        Ok(Command::Ping(args)) => match args.load_config() {
            Ok(cfg) => return ping(&cfg.ipc.socket_path).await,
            Err(err) => {
                eprintln!("erro de configuração: {err}");
                return ExitCode::from(2);
            }
        },
        Ok(Command::Serve(args)) => args,
        Err(err) => {
            eprintln!("{err}\n{}", cli::HELP);
            return ExitCode::from(2);
        }
    };
    let config = match serve_args.load_config() {
        Ok(config) => config,
        Err(err) => {
            eprintln!("erro de configuração: {err}");
            return ExitCode::from(2);
        }
    };
    let _pid_guard = match serve_args.pid_file.as_deref().map(PidFileGuard::create) {
        Some(Ok(g)) => Some(g),
        Some(Err(err)) => {
            eprintln!("erro ao gravar pid-file: {err}");
            return ExitCode::FAILURE;
        }
        None => None,
    };
    if let Err(err) = logging::init(&config.log) {
        eprintln!("erro ao iniciar o logging: {err}");
        return ExitCode::from(2);
    }

    async {
        info!(
            version = build_info::version_line(),
            mode = ?serve_args.mode,
            allocator = alloc::ALLOCATOR,
            heap_bytes = alloc::stats().map(|s| s.allocated),
            "servidor iniciado"
        );
        info!(
            max_capacity = config.cache.max_capacity,
            default_ttl_secs = config.cache.default_ttl_secs,
            min_score = %config.similarity.min_score,
            memory_max_bytes = config.memory.max_bytes,
            persistence = ?config.persistence.path,
            "configuração carregada"
        );
    }
    .instrument(info_span!("startup"))
    .await;
    let code = match run(&config).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            error!(%err, "servidor encerrado com erro");
            ExitCode::FAILURE
        }
    };
    // A leitura do stdin é bloqueante e o runtime esperaria por ela no fim
    // (um SIGTERM com o stdin aberto travaria a saída): tudo já foi liberado.
    if serve_args.mcp_stdio || mcp_stdio_requested() {
        std::process::exit(i32::from(code != ExitCode::SUCCESS));
    }
    code
}

/// `--mcp-stdio`: atende o MCP em stdin/stdout, além do IPC e da API HTTP.
fn mcp_stdio_requested() -> bool {
    std::env::args().any(|a| a == "--mcp-stdio")
}

/// Sobe o IPC (socket Unix; no Windows, named pipe) e, se ligada, a API HTTP,
/// que param no mesmo SIGINT ou SIGTERM (Ctrl+C ou Ctrl+Break no Windows). O
/// socket criado sai no fim, por qualquer caminho (guarda no `Drop`).
async fn run(config: &Config) -> Result<(), Box<dyn Error>> {
    use semantic_cache_ipc::server::{serve, shutdown_signal};
    use semantic_cache_server::dispatch::{Dispatcher, ServerCache};
    use std::time::Duration;
    use tokio::sync::watch;

    // O tratador entra antes dos binds: um sinal na partida encerra limpo.
    let signal = shutdown_signal()?;
    #[cfg(unix)]
    let (listener, _socket) = semantic_cache_ipc::server::bind_owned(&config.ipc.socket_path)?;
    #[cfg(windows)]
    let listener = semantic_cache_ipc::server::bind_pipe(&config.ipc.socket_path)?;
    let budget = MemoryBudget::new(&config.memory)?;
    let sled = match &config.persistence.path {
        Some(path) => Some(Arc::new(SledStore::open(path, &config.persistence)?)),
        None => None,
    };
    let cache = Arc::new(ServerCache::new(config, budget.clone(), sled.clone())?);
    let _ = budget.set_evictor(&cache);
    let http = bind_http(config, budget, sled.clone(), Arc::clone(&cache)).await?;
    info!(path = %config.ipc.socket_path.display(), "ipc no ar");
    #[cfg(unix)]
    if semantic_cache_ipc::server::in_shared_dir(&config.ipc.socket_path) {
        let hint = "em produção, use um diretório privado do serviço";
        warn!(hint, "socket num diretório em que outros usuários escrevem");
    }
    let (stop, stopping) = watch::channel(false);
    let stop = Arc::new(stop);
    let signal_stop = Arc::clone(&stop);
    tokio::spawn(async move {
        signal.await;
        signal_stop.send_replace(true);
    });
    if mcp_stdio_requested() {
        // O fim do stdin (o cliente MCP saiu) encerra o servidor inteiro.
        let (cache, stop) = (Arc::clone(&cache), Arc::clone(&stop));
        tokio::spawn(async move {
            let stdin = tokio::io::BufReader::new(tokio::io::stdin());
            let max = semantic_cache_server::mcp_stdio::MAX_LINE_BYTES;
            if let Err(err) =
                semantic_cache_server::mcp_stdio::serve(&cache, stdin, tokio::io::stdout(), max)
                    .await
            {
                error!(%err, "mcp stdio encerrado com erro");
            }
            stop.send_replace(true);
        });
        info!("mcp stdio no ar");
    }
    let stopped = |mut rx: watch::Receiver<bool>| async move {
        let _ = rx.wait_for(|&s| s).await;
    };
    let (drain, limits) = (config.ipc.drain_timeout(), config.ipc.limits());
    let ipc = serve(
        listener,
        Dispatcher(cache),
        stopped(stopping.clone()),
        limits,
    );
    let http = async {
        let Some((listener, app)) = http else {
            return Ok(());
        };
        let graceful = axum::serve(listener, app).with_graceful_shutdown(stopped(stopping.clone()));
        graceful.await
    };
    // O IPC aborta as conexões no prazo; o axum não tem prazo de drenagem, então
    // depois do sinal o processo sai em `drain` + 1 s com o que estiver aberto.
    let deadline = async {
        stopped(stopping.clone()).await;
        tokio::time::sleep(drain + Duration::from_secs(1)).await;
    };
    tokio::select! {
        ((), served) = async { tokio::join!(ipc, http) } => served?,
        () = deadline => warn!("encerramento passou do prazo; saindo com conexões abertas"),
    }
    if let Some(store) = &sled {
        store.flush()?;
    }
    Ok(())
}

/// `admin <comando>` ([`semantic_cache_server::admin`]): sai 0 com a resposta
/// impressa, 1 se o pedido falhar e 2 em erro de uso ou de configuração.
async fn admin() -> ExitCode {
    use semantic_cache_server::admin::{execute, parse_args, USAGE};

    let inv = match parse_args(std::env::args().skip(2)) {
        Ok(inv) => inv,
        Err(err) => {
            eprintln!("{err}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let addr = match inv
        .addr
        .map_or_else(|| Config::load().map(|c| c.http.listen), Ok)
    {
        Ok(addr) => addr,
        Err(err) => {
            eprintln!("erro de configuração: {err}");
            return ExitCode::from(2);
        }
    };
    match execute(&inv, addr).await {
        Ok(text) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("admin: {err}");
            ExitCode::FAILURE
        }
    }
}

/// `--ping`: a prontidão do contrato da imagem, um PING respondido pelo socket
/// (no Windows, pelo pipe) e pelo mesmo uid do servidor, para o HEALTHCHECK de
/// uma imagem sem shell. Sai 0 com o PONG do pedido; 1 com outra resposta, com
/// erro ou sem resposta em 2 s.
async fn ping(path: &Path) -> ExitCode {
    use semantic_cache_ipc::frame::{encode, kind, read_frame};
    use tokio::io::AsyncWriteExt;

    let probe = async {
        #[cfg(unix)]
        let mut conn = tokio::net::UnixStream::connect(path).await?;
        #[cfg(windows)]
        let mut conn = tokio::net::windows::named_pipe::ClientOptions::new().open(path)?;
        conn.write_all(&encode(kind::PING, 0, 1, b"")?).await?;
        let reply = read_frame(&mut conn).await?;
        Ok::<_, Box<dyn Error>>(reply.is_some_and(|f| (f.kind, f.request_id) == (kind::PONG, 1)))
    };
    let failure = match tokio::time::timeout(std::time::Duration::from_secs(2), probe).await {
        Ok(Ok(true)) => return ExitCode::SUCCESS,
        Ok(Ok(false)) => "a resposta não foi o PONG do pedido".to_owned(),
        Ok(Err(err)) => err.to_string(),
        Err(_) => "sem resposta em 2 s".to_owned(),
    };
    eprintln!("ping {}: {failure}", path.display());
    ExitCode::FAILURE
}

/// Abre a porta da API HTTP de depuração, se ligada, já com as rotas.
///
/// ponytail: sem prazo para cabeçalho lento (o `axum::serve` não expõe); o
/// upgrade é `hyper-util` com `header_read_timeout`.
async fn bind_http(
    config: &Config,
    budget: MemoryBudget,
    store: Option<Arc<SledStore>>,
    cache: Arc<semantic_cache_server::dispatch::ServerCache>,
) -> Result<Option<(TcpListener, Router)>, Box<dyn Error>> {
    if !config.http.enabled {
        return Ok(None);
    }
    let listener = TcpListener::bind(config.http.listen).await?;
    let addr = listener.local_addr()?;
    if !addr.ip().is_loopback() {
        warn!(%addr, "api de depuração fora do loopback: expõe o conteúdo do cache");
    }
    info!(%addr, "api http de depuração no ar");
    let mut routes =
        http::routes(store, budget).merge(semantic_cache_server::http_cache::routes(cache));
    if let Some(handle) = logging::global_handle().cloned() {
        routes = routes.merge(http::log_routes(handle));
    }
    let app = http::with_limits(routes, &config.http);
    Ok(Some((listener, app)))
}
