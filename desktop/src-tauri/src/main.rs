// 헤르메스 데스크톱 셸 (Tauri 2)
//
// 하는 일
//   1. 스플래시 창을 띄운다.
//   2. uv로 헤르메스 전용 Python 환경을 맞춘다 (처음 실행 때만 패키지 설치).
//   3. 빈 포트에 엔진(FastAPI)을 띄우고, 준비되면 창을 엔진 화면으로 옮긴다.
//   4. 창을 닫으면 엔진과 그 자식 프로세스(실험·Claude Code)를 함께 종료한다.
// 외부 링크(레퍼런스 등)는 앱 안이 아니라 기본 브라우저로 연다.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use serde::Serialize;
use tauri::webview::NewWindowResponse;
use tauri::{AppHandle, Manager, RunEvent, State, Url, WebviewUrl, WebviewWindowBuilder};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const HEALTH_TIMEOUT: Duration = Duration::from_secs(90);

#[derive(Clone, Serialize, Default)]
struct Status {
    message: String,
    detail: String,
    error: bool,
}

#[derive(Default)]
struct Engine {
    status: Mutex<Status>,
    child: Mutex<Option<Child>>,
    starting: Mutex<bool>,
}

struct Paths {
    backend: PathBuf,
    venv: PathBuf,
    uv: PathBuf,
    sources: PathBuf,
    log: PathBuf,
    release: bool,
}

/// Windows 확장 경로 접두사(\\?\)를 떼어 Python·uv가 다루기 쉽게 한다.
fn clean(p: PathBuf) -> PathBuf {
    let s = p.to_string_lossy();
    match s.strip_prefix(r"\\?\") {
        Some(rest) => PathBuf::from(rest),
        None => p,
    }
}

/// 이전 버전이 %LOCALAPPDATA%\Hermes\venv에 만든 헤르메스 전용 Python 환경을 새 폴더로 옮긴다.
/// pyvenv.cfg의 prompt로 헤르메스 것인지 확인하고, 옮기지 못하면 새로 설치한다 (uv sync).
fn move_legacy_venv(old: &Path, new: &Path) {
    if new.exists() {
        return;
    }
    let ours = fs::read_to_string(old.join("pyvenv.cfg"))
        .map(|c| c.lines().any(|l| l.replace(' ', "") == "prompt=hermes-engine"))
        .unwrap_or(false);
    if ours {
        if let Some(dir) = new.parent() {
            let _ = fs::create_dir_all(dir);
        }
        let _ = fs::rename(old, new);
    }
}

fn paths(app: &AppHandle) -> Paths {
    // 'Hermes' 폴더는 같은 이름의 다른 프로그램도 쓰므로 전용 폴더(HermesAI)를 쓴다 (엔진 config.py와 같은 위치)
    let base = app.path().local_data_dir().unwrap_or_else(|_| std::env::temp_dir());
    let local = base.join("HermesAI");
    let log = local.join("logs").join("engine.log");
    if cfg!(debug_assertions) {
        // 개발 실행(tauri dev): 저장소의 backend/.venv와 프로젝트 python/, R/ 폴더를 그대로 쓴다
        let root = clean(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join(".."));
        return Paths {
            backend: root.join("backend"),
            venv: root.join("backend").join(".venv"),
            uv: PathBuf::from("uv"),
            sources: root,
            log,
            release: false,
        };
    }
    // 설치본: 코드는 설치 폴더(리소스), Python 환경은 %LOCALAPPDATA%\HermesAI\venv, 소스는 문서\Hermes
    let res = clean(app.path().resource_dir().unwrap_or_default());
    let bundled_uv = res.join("bin").join("uv.exe");
    let docs = app.path().document_dir().unwrap_or_else(|_| local.clone()).join("Hermes");
    move_legacy_venv(&base.join("Hermes").join("venv"), &local.join("venv"));
    Paths {
        backend: res.join("backend"),
        venv: local.join("venv"),
        uv: if bundled_uv.exists() { bundled_uv } else { PathBuf::from("uv") },
        sources: docs,
        log,
        release: true,
    }
}

fn set_status(app: &AppHandle, message: &str, detail: &str, error: bool) {
    let engine: State<Engine> = app.state();
    *engine.status.lock().unwrap() = Status { message: message.into(), detail: detail.into(), error };
}

fn hidden(cmd: &mut Command) -> &mut Command {
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd
}

fn log_file(path: &Path) -> std::io::Result<File> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    OpenOptions::new().create(true).append(true).open(path)
}

fn log_tail(path: &Path, lines: usize) -> String {
    let text = fs::read_to_string(path).unwrap_or_default();
    let all: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}

fn free_port() -> std::io::Result<u16> {
    Ok(TcpListener::bind("127.0.0.1:0")?.local_addr()?.port())
}

fn healthy(port: u16) -> bool {
    let Ok(mut s) = TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), Duration::from_millis(500)) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
    if s.write_all(b"GET /api/health HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n").is_err() {
        return false;
    }
    let mut buf = String::new();
    let _ = s.read_to_string(&mut buf);
    buf.starts_with("HTTP/1.1 200") || buf.starts_with("HTTP/1.0 200")
}

/// 엔진과 그 자식 프로세스(실험 실행, Claude Code)까지 함께 종료
fn kill_engine(app: &AppHandle) {
    let engine: State<Engine> = app.state();
    let taken = engine.child.lock().unwrap().take();
    if let Some(mut child) = taken {
        let pid = child.id().to_string();
        let _ = hidden(&mut Command::new("taskkill")).args(["/PID", &pid, "/T", "/F"]).status();
        let _ = child.kill();
        let _ = child.wait();
    }
}

fn start_engine(app: AppHandle) {
    {
        let engine: State<Engine> = app.state();
        let mut starting = engine.starting.lock().unwrap();
        if *starting {
            return;
        }
        *starting = true;
    }
    thread::spawn(move || {
        if let Err(msg) = boot(&app) {
            let p = paths(&app);
            let detail = format!("{msg}\n\n로그: {}\n{}", p.log.display(), log_tail(&p.log, 12));
            set_status(&app, "헤르메스 엔진을 시작하지 못했습니다", &detail, true);
            kill_engine(&app);
        }
        let engine: State<Engine> = app.state();
        *engine.starting.lock().unwrap() = false;
    });
}

fn boot(app: &AppHandle) -> Result<(), String> {
    let p = paths(app);
    let mut log = log_file(&p.log).map_err(|e| format!("로그 파일을 만들 수 없습니다: {e}"))?;
    let _ = writeln!(log, "\n===== Hermes 시작 (release={}) =====", p.release);
    let python = p.venv.join("Scripts").join("python.exe");

    // 1) 전용 Python 환경 맞추기 (이미 맞으면 1~2초)
    let first = !python.exists();
    set_status(
        app,
        if first { "처음 실행: 분석 패키지를 설치하고 있습니다" } else { "Python 환경 확인 중…" },
        if first { "pandas · scikit-learn · statsmodels · xgboost 등 (인터넷 필요, 1~3분)" } else { "" },
        false,
    );
    let mut sync = Command::new(&p.uv);
    sync.args(["sync", "--frozen", "--inexact"])
        .current_dir(&p.backend)
        .env("UV_PROJECT_ENVIRONMENT", &p.venv)
        .stdout(Stdio::from(log.try_clone().map_err(|e| e.to_string())?))
        .stderr(Stdio::from(log.try_clone().map_err(|e| e.to_string())?));
    if p.release {
        sync.arg("--no-dev");
    }
    let ok = hidden(&mut sync)
        .status()
        .map_err(|e| format!("uv를 실행할 수 없습니다 ({}): {e}", p.uv.display()))?;
    if !ok.success() || !python.exists() {
        return Err("Python 환경을 준비하지 못했습니다. 인터넷 연결과 Python 3.12 설치 여부를 확인하세요.".into());
    }

    // 2) 엔진 실행
    set_status(app, "헤르메스 엔진을 시작하고 있습니다…", "", false);
    let port = free_port().map_err(|e| format!("빈 포트를 찾을 수 없습니다: {e}"))?;
    let port_s = port.to_string();
    let mut cmd = Command::new(&python);
    cmd.args(["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", &port_s])
        .current_dir(&p.backend)
        .env("HERMES_SOURCE_DIR", &p.sources)
        .env("HERMES_PARENT_PID", std::process::id().to_string()) // 앱이 강제로 끝나도 엔진이 스스로 끝나게
        .env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .stdout(Stdio::from(log.try_clone().map_err(|e| e.to_string())?))
        .stderr(Stdio::from(log.try_clone().map_err(|e| e.to_string())?));
    let child = hidden(&mut cmd).spawn().map_err(|e| format!("엔진을 실행할 수 없습니다: {e}"))?;
    {
        let engine: State<Engine> = app.state();
        *engine.child.lock().unwrap() = Some(child);
    }

    // 3) 준비될 때까지 대기 → 창을 엔진 화면으로
    let t0 = Instant::now();
    loop {
        if healthy(port) {
            break;
        }
        {
            let engine: State<Engine> = app.state();
            let mut guard = engine.child.lock().unwrap();
            if let Some(c) = guard.as_mut() {
                if let Ok(Some(code)) = c.try_wait() {
                    return Err(format!("엔진이 종료되었습니다 (코드 {code})."));
                }
            }
        }
        if t0.elapsed() > HEALTH_TIMEOUT {
            return Err("엔진이 제한 시간 안에 응답하지 않았습니다.".into());
        }
        thread::sleep(Duration::from_millis(300));
    }
    set_status(app, "준비 완료", "", false);
    let url: Url = format!("http://127.0.0.1:{port}/").parse().map_err(|e| format!("{e}"))?;
    let win = app.get_webview_window("main").ok_or("창을 찾을 수 없습니다.")?;
    win.navigate(url).map_err(|e| format!("화면을 열 수 없습니다: {e}"))?;
    Ok(())
}

fn is_internal(url: &Url) -> bool {
    matches!(url.scheme(), "tauri" | "about" | "data")
        || matches!(url.host_str(), Some("127.0.0.1") | Some("localhost") | Some("tauri.localhost"))
}

fn open_external(url: &Url) {
    if matches!(url.scheme(), "http" | "https" | "mailto") {
        let _ = hidden(&mut Command::new("rundll32")).args(["url.dll,FileProtocolHandler", url.as_str()]).spawn();
    }
}

#[tauri::command]
fn engine_status(engine: State<Engine>) -> Status {
    engine.status.lock().unwrap().clone()
}

#[tauri::command]
fn retry_engine(app: AppHandle) {
    kill_engine(&app);
    set_status(&app, "다시 시도하는 중…", "", false);
    start_engine(app);
}

fn main() {
    let app = tauri::Builder::default()
        .manage(Engine::default())
        .invoke_handler(tauri::generate_handler![engine_status, retry_engine])
        .setup(|app| {
            let win = WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
                .title("Hermes · AI 데이터과학자")
                .inner_size(1280.0, 800.0) // 화면보다 크면 최대화가 무시되므로 작게 만든 뒤 최대화
                .min_inner_size(1024.0, 640.0)
                .center()
                .on_navigation(|url| {
                    if is_internal(url) {
                        return true;
                    }
                    open_external(url);
                    false
                })
                .on_new_window(|url, _features| {
                    open_external(&url);
                    NewWindowResponse::Deny
                })
                .build()?;
            let _ = win.maximize();
            start_engine(app.handle().clone());
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("Tauri 앱을 만들 수 없습니다");

    app.run(|handle, event| {
        if let RunEvent::Exit = event {
            kill_engine(handle);
        }
    });
}
