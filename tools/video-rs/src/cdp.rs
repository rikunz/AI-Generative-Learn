//! Klien Chrome DevTools Protocol minimal: satu halaman, panggilan sinkron.
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{
    error::Error,
    fs,
    io::{Read, Write},
    net::TcpStream,
    path::PathBuf,
    process::{Child, Command, Stdio},
    thread::sleep,
    time::{Duration, Instant},
};
use tungstenite::{Message, WebSocket};

type Res<T> = Result<T, Box<dyn Error>>;

pub struct Browser {
    child: Child,
    dir: PathBuf,
    ws: WebSocket<TcpStream>,
    id: u64,
}

fn chrome_path() -> Res<PathBuf> {
    if let Ok(p) = std::env::var("CHROME") {
        return Ok(p.into());
    }
    let local = std::env::var("LOCALAPPDATA").unwrap_or_default();
    [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe".to_string(),
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe".to_string(),
        format!(r"{local}\Google\Chrome\Application\chrome.exe"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe".to_string(),
    ]
    .into_iter()
    .map(PathBuf::from)
    .find(|p| p.exists())
    .ok_or_else(|| "Chrome/Edge tidak ditemukan; set variabel CHROME".into())
}

fn http_get(port: u16, path: &str) -> Res<String> {
    let mut s = TcpStream::connect(("127.0.0.1", port))?;
    s.set_read_timeout(Some(Duration::from_secs(5)))?;
    write!(s, "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")?;
    let (mut buf, mut tmp) = (Vec::new(), [0u8; 4096]);
    loop {
        match s.read(&mut tmp) {
            Ok(0) | Err(_) => break,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
        }
        let t = String::from_utf8_lossy(&buf);
        if let Some((_, body)) = t.split_once("\r\n\r\n") {
            if serde_json::from_str::<Value>(body).is_ok() {
                return Ok(body.to_string());
            }
        }
    }
    Err("respons DevTools tidak lengkap".into())
}

impl Browser {
    pub fn launch() -> Res<Self> {
        let dir = std::env::temp_dir().join(format!("video-rs-{}", std::process::id()));
        fs::create_dir_all(&dir)?;
        let child = Command::new(chrome_path()?)
            .args(["--headless=new", "--remote-debugging-port=0", "--no-first-run", "--no-default-browser-check", "--hide-scrollbars", "--mute-audio"])
            .args(["--allow-file-access-from-files", "--force-color-profile=srgb", "--use-angle=d3d11", "--enable-gpu", "--ignore-gpu-blocklist", "--window-size=1920,1080"])
            .arg(format!("--user-data-dir={}", dir.display()))
            .arg("about:blank")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        let (t0, f) = (Instant::now(), dir.join("DevToolsActivePort"));
        let port: u16 = loop {
            if let Some(p) = fs::read_to_string(&f).ok().and_then(|s| s.lines().next().and_then(|l| l.parse().ok())) {
                break p;
            }
            if t0.elapsed() > Duration::from_secs(40) {
                return Err("Chrome tidak membuka port DevTools".into());
            }
            sleep(Duration::from_millis(100));
        };
        let targets: Value = serde_json::from_str(&http_get(port, "/json/list")?)?;
        let page = targets.as_array().and_then(|v| v.iter().find(|t| t["type"] == "page")).ok_or("tidak ada target halaman")?;
        let url = page["webSocketDebuggerUrl"].as_str().ok_or("tanpa URL WebSocket")?.replace("localhost", "127.0.0.1");
        let sock = TcpStream::connect(("127.0.0.1", port))?;
        sock.set_nodelay(true)?;
        sock.set_read_timeout(Some(Duration::from_secs(120)))?;
        let cfg = tungstenite::protocol::WebSocketConfig::default().max_message_size(None).max_frame_size(None);
        let (ws, _) = tungstenite::client::client_with_config(url.as_str(), sock, Some(cfg)).map_err(|e| format!("WebSocket: {e}"))?;
        Ok(Self { child, dir, ws, id: 0 })
    }

    pub fn send(&mut self, method: &str, params: Value) -> Res<Value> {
        self.id += 1;
        let id = self.id;
        self.ws.send(Message::text(json!({"id": id, "method": method, "params": params}).to_string()))?;
        loop {
            if let Message::Text(t) = self.ws.read()? {
                let v: Value = serde_json::from_str(&t)?;
                if v["id"] == id {
                    if let Some(e) = v.get("error") {
                        return Err(format!("{method}: {e}").into());
                    }
                    return Ok(v["result"].clone());
                }
                if v["method"] == "Runtime.exceptionThrown" {
                    eprintln!("[halaman] {}", v["params"]["exceptionDetails"]["exception"]["description"].as_str().unwrap_or("exception"));
                }
            }
        }
    }

    pub fn navigate(&mut self, url: &str) -> Res<()> {
        self.send("Page.navigate", json!({"url": url}))?;
        let t0 = Instant::now();
        while self.eval("document.readyState === 'complete' && location.href !== 'about:blank'")? != Value::Bool(true) {
            if t0.elapsed() > Duration::from_secs(60) {
                return Err("halaman tidak selesai dimuat".into());
            }
            sleep(Duration::from_millis(100));
        }
        Ok(())
    }

    pub fn eval(&mut self, js: &str) -> Res<Value> {
        let r = self.send("Runtime.evaluate", json!({"expression": js, "awaitPromise": true, "returnByValue": true}))?;
        if let Some(e) = r.get("exceptionDetails") {
            return Err(format!("JS: {}", e["exception"]["description"].as_str().unwrap_or(&e.to_string())).into());
        }
        Ok(r["result"]["value"].clone())
    }

    pub fn screenshot(&mut self, format: &str, quality: u8) -> Res<Vec<u8>> {
        let mut p = json!({"format": format, "optimizeForSpeed": true});
        if format == "jpeg" {
            p["quality"] = json!(quality);
        }
        let r = self.send("Page.captureScreenshot", p)?;
        Ok(STANDARD.decode(r["data"].as_str().ok_or("screenshot kosong")?)?)
    }
}

impl Drop for Browser {
    fn drop(&mut self) {
        // matikan hanya proses Chrome yang diluncurkan sendiri beserta anaknya
        let _ = Command::new("taskkill").args(["/PID", &self.child.id().to_string(), "/T", "/F"]).stdout(Stdio::null()).stderr(Stdio::null()).status();
        // proses Chrome bisa menggantung lama saat ditutup (RAM tertekan): tunggu paling lama 3 detik
        for _ in 0..30 {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                break;
            }
            sleep(Duration::from_millis(100));
        }
        let _ = fs::remove_dir_all(&self.dir);
    }
}
