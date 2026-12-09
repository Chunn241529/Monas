//! monas web console — auth API + UI tĩnh, một binary riêng (axum).
//!
//! Dùng CHUNG file với daemon Python: `$MONAS_HOME/accounts.json` (schema y hệt omni/auth.py),
//! `keys.json` (token tĩnh legacy), `usage.jsonl` (+ `pricing.json` để quy tiền).
//! Nhờ vậy token phát ở đây được API Python chấp nhận ngay, và `mn user ...` vẫn quản trị được.

use std::collections::{BTreeMap, HashMap};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{ConnectInfo, Path, Query, State};
use axum::body::Body;
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode, Uri};
use axum::response::{Html, IntoResponse, Redirect, Response};
use axum::routing::{any, delete, get, post};
use axum::{Json, Router};
use base64::Engine;
use chrono::{Local, TimeZone};
use rand::RngCore;
use scrypt::{scrypt, Params};
use serde::{Deserialize, Serialize};
use futures_util::StreamExt;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

const MIN_PASSWORD: usize = 8;
const SCRYPT_LOG_N: u8 = 14; // n = 2^14 — PHẢI khớp omni/auth.py

// ---------- cấu hình ----------

#[derive(Clone)]
struct Cfg {
    home: PathBuf,
    pricing: PathBuf,
    register_code: String,
    register_quota: i64,
    token_ttl_days: i64,
    markup: f64,
    api_url: String,
    master_url: String,
}

impl Cfg {
    fn from_env() -> Self {
        let home = std::env::var("MONAS_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                let base = std::env::var("USERPROFILE")
                    .or_else(|_| std::env::var("HOME"))
                    .unwrap_or_else(|_| ".".into());
                PathBuf::from(base).join(".omni")
            });
        let pricing = std::env::var("MONAS_PRICING")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                let local = home.join("pricing.json");
                if local.exists() {
                    local
                } else {
                    // dev: chạy từ webd/ → ../omni/pricing.json
                    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../omni/pricing.json")
                }
            });
        let num = |k: &str, d: f64| -> f64 {
            std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
        };
        Cfg {
            home,
            pricing,
            register_code: std::env::var("MONAS_REGISTER_CODE").unwrap_or_default(),
            register_quota: num("MONAS_REGISTER_QUOTA", 100.0) as i64,
            token_ttl_days: num("MONAS_TOKEN_TTL_DAYS", 30.0) as i64,
            markup: num("MONAS_MARKUP", 1.25),
            api_url: std::env::var("MONAS_API_URL")
                .unwrap_or_else(|_| "http://127.0.0.1:8090".into()),
            // "" = máy server tổng (auth local); mặc định = server tổng cho web end user
            master_url: std::env::var("MONAS_MASTER_URL").unwrap_or_else(|_| "https://monas.io.vn".into()),
        }
    }
    fn accounts(&self) -> PathBuf { self.home.join("accounts.json") }
    fn keys(&self) -> PathBuf { self.home.join("keys.json") }
    fn usage(&self) -> PathBuf { self.home.join("usage.jsonl") }
    fn master_mode(&self) -> bool {
        let m = self.master_url.trim();
        !m.is_empty() && m != "self" && m != "local" // "self"/"local" = máy server tổng
    }
}

// ---------- accounts.json (schema khớp omni/auth.py) ----------

#[derive(Serialize, Deserialize, Default, Clone)]
struct Accounts {
    #[serde(default)]
    users: BTreeMap<String, User>,
    #[serde(default)]
    tokens: BTreeMap<String, Token>,
    #[serde(flatten)]
    extra: Map<String, Value>,
}

#[derive(Serialize, Deserialize, Clone)]
struct User {
    #[serde(default)]
    pw: String,
    #[serde(default)]
    quota_per_day: i64,
    #[serde(default)]
    created: i64,
    #[serde(default)]
    disabled: bool,
    #[serde(flatten)]
    extra: Map<String, Value>,
}

#[derive(Serialize, Deserialize, Clone)]
struct Token {
    #[serde(default)]
    user: String,
    #[serde(default)]
    created: i64,
    #[serde(default)]
    id: String,
    #[serde(default)]
    label: String,
    #[serde(default)]
    expires: i64,
    #[serde(flatten)]
    extra: Map<String, Value>,
}

fn now() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

fn read_accounts(path: &PathBuf) -> Accounts {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn write_accounts(path: &PathBuf, acc: &Accounts) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(acc)?)?;
    std::fs::rename(&tmp, path)
}

fn sha256_hex(s: &str) -> String {
    hex::encode(Sha256::digest(s.as_bytes()))
}

fn hash_password(password: &str) -> String {
    let mut salt = [0u8; 16];
    rand::rng().fill_bytes(&mut salt);
    let params = Params::new(SCRYPT_LOG_N, 8, 1, 32).expect("scrypt params");
    let mut out = [0u8; 32];
    scrypt(password.as_bytes(), &salt, &params, &mut out).expect("scrypt");
    format!("scrypt${}${}", hex::encode(salt), hex::encode(out))
}

fn verify_password(password: &str, stored: &str) -> bool {
    let parts: Vec<&str> = stored.split('$').collect();
    if parts.len() != 3 || parts[0] != "scrypt" {
        return false;
    }
    let (Ok(salt), Ok(want)) = (hex::decode(parts[1]), hex::decode(parts[2])) else {
        return false;
    };
    let Ok(params) = Params::new(SCRYPT_LOG_N, 8, 1, 32) else { return false };
    let mut out = [0u8; 32];
    if scrypt(password.as_bytes(), &salt, &params, &mut out).is_err() {
        return false;
    }
    out.ct_eq(want.as_slice()).into()
}

fn issue_token(acc: &mut Accounts, user: &str, ttl_days: i64, label: &str) -> String {
    let mut raw = [0u8; 32];
    rand::rng().fill_bytes(&mut raw);
    let token = format!("mn-{}", base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(raw));
    let mut idb = [0u8; 4];
    rand::rng().fill_bytes(&mut idb);
    let t = now();
    acc.tokens.retain(|_, v| v.expires > t); // dọn token hết hạn
    acc.tokens.insert(
        sha256_hex(&token),
        Token { user: user.to_string(), created: t, id: hex::encode(idb),
                label: label.chars().take(60).collect(), expires: t + ttl_days * 86400, extra: Map::new() },
    );
    token
}

struct Ident {
    user: String,
    quota: i64,
    token: String,
}

fn token_from_headers(h: &HeaderMap) -> String {
    if let Some(v) = h.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        if let Some(rest) = v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")) {
            return rest.trim().to_string();
        }
    }
    h.get("x-api-key").and_then(|v| v.to_str().ok()).unwrap_or("").trim().to_string()
}

fn identity(cfg: &Cfg, token: &str) -> Option<Ident> {
    if token.is_empty() {
        return None;
    }
    let acc = read_accounts(&cfg.accounts());
    if let Some(t) = acc.tokens.get(&sha256_hex(token)) {
        if t.expires > now() {
            if let Some(u) = acc.users.get(&t.user) {
                if !u.disabled {
                    return Some(Ident { user: t.user.clone(), quota: u.quota_per_day, token: token.into() });
                }
            }
        }
    }
    // keys.json legacy: {sk-...: {user, quota_per_day}}
    if let Ok(raw) = std::fs::read_to_string(cfg.keys()) {
        if let Ok(map) = serde_json::from_str::<HashMap<String, Value>>(&raw) {
            if let Some(e) = map.get(token) {
                let user = e.get("user").and_then(|v| v.as_str()).unwrap_or("user").to_string();
                let quota = e.get("quota_per_day").and_then(|v| v.as_i64()).unwrap_or(1000);
                return Some(Ident { user, quota, token: token.into() });
            }
        }
    }
    None
}

// ---------- phiên đăng nhập (Bearer hoặc cookie `monas_session`) ----------

fn cookie_value(h: &HeaderMap, name: &str) -> String {
    let raw = h.get(header::COOKIE).and_then(|v| v.to_str().ok()).unwrap_or("");
    let prefix = format!("{name}=");
    raw.split(';').map(str::trim)
        .find_map(|p| p.strip_prefix(prefix.as_str()).map(|s| s.to_string()))
        .unwrap_or_default()
}

/// Token phiên: Bearer header trước, cookie `monas_session` sau (cho tải trang HTML).
fn session_token(h: &HeaderMap) -> String {
    let t = token_from_headers(h);
    if t.is_empty() { cookie_value(h, "monas_session") } else { t }
}

/// None = chưa đăng nhập. Local: tra accounts.json; chế độ master: hỏi `GET {master}/auth/me` (cache 60s).
async fn valid_session(app: &App, h: &HeaderMap) -> Option<String> {
    let tok = session_token(h);
    if tok.is_empty() {
        return None;
    }
    if !app.cfg.master_mode() {
        return identity(&app.cfg, &tok).map(|_| tok);
    }
    if app.sess_cache.lock().unwrap().get(&tok).is_some_and(|t| t.elapsed().as_secs() < 60) {
        return Some(tok);
    }
    let url = format!("{}/auth/me", app.cfg.master_url.trim_end_matches('/'));
    let ok = app.http.get(url).header(header::AUTHORIZATION, format!("Bearer {tok}"))
        .send().await.map(|r| r.status().is_success()).unwrap_or(false);
    if ok {
        app.sess_cache.lock().unwrap().insert(tok.clone(), Instant::now());
        Some(tok)
    } else {
        None
    }
}

fn want_secure(h: &HeaderMap) -> bool {
    h.get("x-forwarded-proto").and_then(|v| v.to_str().ok()) == Some("https")
}

fn session_cookie(token: &str, secure: bool) -> String {
    format!("monas_session={token}; HttpOnly; SameSite=Lax; Path=/; Max-Age=2592000{}",
            if secure { "; Secure" } else { "" })
}

/// JSON response + cookie phiên khi có access_token (login/register local lẫn proxy master).
fn json_with_cookie(body: Value, token: Option<&str>, secure: bool) -> Response {
    let mut r = Json(body).into_response();
    if let Some(tok) = token {
        if let Ok(v) = HeaderValue::from_str(&session_cookie(tok, secure)) {
            r.headers_mut().insert(header::SET_COOKIE, v);
        }
    }
    r
}

// ---------- chống dò mật khẩu / spam đăng ký ----------

#[derive(Default)]
struct Guard {
    hits: Mutex<HashMap<String, Vec<Instant>>>,
}

impl Guard {
    /// 0 = được thử; >0 = số giây phải chờ.
    fn wait(&self, key: &str, max: usize, window_secs: u64) -> u64 {
        let mut g = self.hits.lock().unwrap();
        let now = Instant::now();
        let v = g.entry(key.to_string()).or_default();
        v.retain(|t| now.duration_since(*t).as_secs() < window_secs);
        if v.len() < max {
            return 0;
        }
        window_secs.saturating_sub(now.duration_since(v[0]).as_secs()) + 1
    }
    fn fail(&self, key: &str) {
        self.hits.lock().unwrap().entry(key.to_string()).or_default().push(Instant::now());
    }
    fn ok(&self, key: &str) {
        self.hits.lock().unwrap().remove(key);
    }
}

// ---------- lỗi API (shape giống Python: {"error": {message, type, code}}) ----------

struct ApiErr {
    status: StatusCode,
    message: String,
    code: &'static str,
}

impl ApiErr {
    fn new(status: StatusCode, message: impl Into<String>, code: &'static str) -> Self {
        ApiErr { status, message: message.into(), code }
    }
    fn unauthorized(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::UNAUTHORIZED, msg, "unauthorized")
    }
    fn bad(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, msg, "invalid_request")
    }
    fn too_many(msg: impl Into<String>) -> Self {
        Self::new(StatusCode::TOO_MANY_REQUESTS, msg, "rate_limited")
    }
}

impl IntoResponse for ApiErr {
    fn into_response(self) -> Response {
        let body = json!({"error": {"message": self.message, "type": "authentication_error", "code": self.code}});
        let mut r = (self.status, Json(body)).into_response();
        if self.status == StatusCode::UNAUTHORIZED {
            r.headers_mut().insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer realm=\"monas\""));
        }
        r.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        r
    }
}

// ---------- state ----------

#[derive(Clone)]
struct App {
    cfg: Arc<Cfg>,
    http: reqwest::Client,
    login_guard: Arc<Guard>,
    ip_guard: Arc<Guard>,
    reg_guard: Arc<Guard>,
    sess_cache: Arc<Mutex<HashMap<String, Instant>>>,
}

type ApiResult = Result<Json<Value>, ApiErr>;

fn require_ident(cfg: &Cfg, headers: &HeaderMap) -> Result<Ident, ApiErr> {
    let token = token_from_headers(headers);
    identity(cfg, &token).ok_or_else(|| ApiErr::unauthorized("chưa đăng nhập — lấy token bằng POST /auth/login"))
}

fn client_ip(headers: &HeaderMap, peer: Option<SocketAddr>) -> String {
    headers.get("x-forwarded-for")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(',').next())
        .map(|s| s.trim().to_string())
        .or_else(|| peer.map(|p| p.ip().to_string()))
        .unwrap_or_else(|| "unknown".into())
}

// ---------- handlers ----------

fn page(body: &'static str) -> Response {
    let mut r = Html(body).into_response();
    let h = r.headers_mut();
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    h.insert(header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    h.insert(header::REFERRER_POLICY, HeaderValue::from_static("no-referrer"));
    h.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(
            "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; \
             img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        ),
    );
    r
}

fn login_page() -> Response {
    page(include_str!("../assets/index.html"))
}

/// Trang bắt buộc đăng nhập: thiếu phiên → redirect /login.
async fn gated_page(app: &App, h: &HeaderMap, body: &'static str) -> Response {
    if valid_session(app, h).await.is_none() {
        return Redirect::to("/login").into_response();
    }
    page(body)
}

async fn root(State(app): State<App>, h: HeaderMap) -> Response {
    gated_page(&app, &h, include_str!("../assets/index.html")).await
}

async fn chat_page(State(app): State<App>, h: HeaderMap) -> Response {
    gated_page(&app, &h, include_str!("../assets/chat.html")).await
}

async fn index() -> Response {
    login_page()
}

async fn models_page(State(app): State<App>, h: HeaderMap) -> Response {
    gated_page(&app, &h, include_str!("../assets/models.html")).await
}

async fn models_json(State(app): State<App>, h: HeaderMap) -> Response {
    if valid_session(&app, &h).await.is_none() {
        return ApiErr::unauthorized("chưa đăng nhập").into_response();
    }
    let mut r = (
        [(header::CONTENT_TYPE, "application/json; charset=utf-8")],
        include_str!("../assets/data.json"),
    )
        .into_response();
    let h = r.headers_mut();
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("public, max-age=86400"));
    h.insert(header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    r
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

async fn configz(State(app): State<App>) -> Json<Value> {
    Json(json!({"api_base": "/v1", "register_open": app.cfg.register_code.is_empty()}))
}

#[derive(Deserialize)]
struct LoginBody {
    #[serde(default)]
    username: String,
    #[serde(default)]
    password: String,
    #[serde(default)]
    code: String,
}

async fn login(
    State(app): State<App>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(b): Json<LoginBody>,
) -> Response {
    let ip = client_ip(&headers, Some(peer));
    let who = format!("{}|{}", b.username, ip);
    let wait = app.login_guard.wait(&who, 5, 300).max(app.ip_guard.wait(&ip, 20, 60));
    if wait > 0 {
        return ApiErr::too_many(format!("quá nhiều lần thử sai — chờ {wait}s")).into_response();
    }
    let mut acc = read_accounts(&app.cfg.accounts());
    let user = b.username.trim();
    let ok = match acc.users.get(user) {
        Some(u) => !u.disabled && verify_password(&b.password, &u.pw),
        None => {
            // dummy verify giữ thời gian phản hồi như user có thật
            let _ = verify_password(&b.password, "scrypt$00$00");
            false
        }
    };
    if !ok {
        app.login_guard.fail(&who);
        app.ip_guard.fail(&ip);
        return ApiErr::unauthorized("tên đăng nhập hoặc mật khẩu không đúng").into_response();
    }
    app.login_guard.ok(&who);
    let quota = acc.users.get(user).map(|u| u.quota_per_day).unwrap_or(0);
    let token = issue_token(&mut acc, user, app.cfg.token_ttl_days, "");
    if let Err(e) = write_accounts(&app.cfg.accounts(), &acc) {
        return ApiErr::bad(e.to_string()).into_response();
    }
    json_with_cookie(
        json!({
            "access_token": token, "token_type": "bearer", "expires_in": app.cfg.token_ttl_days * 86400,
            "user": {"name": user, "quota_per_day": quota},
        }),
        Some(&token), want_secure(&headers),
    )
}

async fn register(
    State(app): State<App>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(b): Json<LoginBody>,
) -> Response {
    let ip = client_ip(&headers, Some(peer));
    let wait = app.reg_guard.wait(&ip, 5, 3600);
    if wait > 0 {
        return ApiErr::too_many(format!("quá nhiều đăng ký — chờ {wait}s")).into_response();
    }
    let name = b.username.trim().to_string();
    if name.is_empty() || name.contains(char::is_whitespace) || name.contains('/') || name.contains(':') {
        return ApiErr::bad(format!("tên user không hợp lệ: {name:?}")).into_response();
    }
    if b.password.chars().count() < MIN_PASSWORD {
        return ApiErr::bad(format!("mật khẩu tối thiểu {MIN_PASSWORD} ký tự")).into_response();
    }
    if !app.cfg.register_code.is_empty() && b.code != app.cfg.register_code {
        app.reg_guard.fail(&ip);
        return ApiErr::new(StatusCode::FORBIDDEN, "mã mời không đúng", "invite_required").into_response();
    }
    let mut acc = read_accounts(&app.cfg.accounts());
    if acc.users.contains_key(&name) {
        return ApiErr::bad(format!("user {name:?} đã tồn tại — đổi mật khẩu bằng `mn user passwd`")).into_response();
    }
    acc.users.insert(
        name.clone(),
        User { pw: hash_password(&b.password), quota_per_day: app.cfg.register_quota,
               created: now(), disabled: false, extra: Map::new() },
    );
    let token = issue_token(&mut acc, &name, app.cfg.token_ttl_days, "register");
    if let Err(e) = write_accounts(&app.cfg.accounts(), &acc) {
        return ApiErr::bad(e.to_string()).into_response();
    }
    json_with_cookie(
        json!({
            "access_token": token, "token_type": "bearer", "expires_in": app.cfg.token_ttl_days * 86400,
            "user": {"name": name, "quota_per_day": app.cfg.register_quota},
        }),
        Some(&token), want_secure(&headers),
    )
}

async fn me(State(app): State<App>, headers: HeaderMap) -> ApiResult {
    let ident = require_ident(&app.cfg, &headers)?;
    Ok(Json(json!({"user": ident.user, "quota_per_day": ident.quota})))
}

async fn logout(State(app): State<App>, headers: HeaderMap) -> ApiResult {
    let ident = require_ident(&app.cfg, &headers)?;
    let mut acc = read_accounts(&app.cfg.accounts());
    if acc.tokens.remove(&sha256_hex(&ident.token)).is_none() {
        return Err(ApiErr::unauthorized("token không hợp lệ hoặc đã thu hồi"));
    }
    write_accounts(&app.cfg.accounts(), &acc).map_err(|e| ApiErr::bad(e.to_string()))?;
    Ok(Json(json!({"ok": true})))
}

async fn tokens_list(State(app): State<App>, headers: HeaderMap) -> ApiResult {
    let ident = require_ident(&app.cfg, &headers)?;
    let acc = read_accounts(&app.cfg.accounts());
    let mut rows: Vec<Value> = acc
        .tokens
        .iter()
        .filter(|(_, t)| t.user == ident.user)
        .map(|(h, t)| {
            json!({
                "id": if t.id.is_empty() { h[..8].to_string() } else { t.id.clone() },
                "label": t.label, "created": t.created, "expires": t.expires,
            })
        })
        .collect();
    rows.sort_by_key(|r| -r["created"].as_i64().unwrap_or(0));
    Ok(Json(json!({"tokens": rows})))
}

#[derive(Deserialize)]
struct TokenBody {
    #[serde(default)]
    label: String,
}

async fn tokens_create(State(app): State<App>, headers: HeaderMap, Json(b): Json<TokenBody>) -> ApiResult {
    let ident = require_ident(&app.cfg, &headers)?;
    let mut acc = read_accounts(&app.cfg.accounts());
    let token = issue_token(&mut acc, &ident.user, app.cfg.token_ttl_days, &b.label);
    write_accounts(&app.cfg.accounts(), &acc).map_err(|e| ApiErr::bad(e.to_string()))?;
    Ok(Json(json!({"access_token": token, "token_type": "bearer",
                    "expires_in": app.cfg.token_ttl_days * 86400})))
}

async fn tokens_revoke(State(app): State<App>, headers: HeaderMap, Path(id): Path<String>) -> ApiResult {
    let ident = require_ident(&app.cfg, &headers)?;
    let mut acc = read_accounts(&app.cfg.accounts());
    let hit = acc.tokens.iter().find_map(|(h, t)| {
        let tid = if t.id.is_empty() { h[..8].to_string() } else { t.id.clone() };
        (t.user == ident.user && (tid == id || h.starts_with(&id))).then(|| h.clone())
    });
    match hit {
        Some(h) => {
            acc.tokens.remove(&h);
            write_accounts(&app.cfg.accounts(), &acc).map_err(|e| ApiErr::bad(e.to_string()))?;
            Ok(Json(json!({"ok": true})))
        }
        None => Err(ApiErr::new(StatusCode::NOT_FOUND, "không thấy token", "not_found")),
    }
}

#[derive(Deserialize)]
struct UsageQuery {
    #[serde(default = "default_days")]
    days: i64,
}
fn default_days() -> i64 { 7 }

#[derive(Deserialize, Default, Clone)]
struct Price {
    #[serde(rename = "in", default)]
    input: f64,
    #[serde(default)]
    out: f64,
    #[serde(default)]
    cache_in: Option<f64>,
    #[serde(default)]
    markup: Option<f64>,
    #[serde(flatten)]
    extra: Map<String, Value>,
}

fn pricing(path: &PathBuf) -> HashMap<String, Price> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .and_then(|v| v.get("models").cloned())
        .and_then(|m| serde_json::from_value::<HashMap<String, Price>>(m).ok())
        .unwrap_or_default()
}

fn price_of(models: &HashMap<String, Price>, model: &str) -> Option<Price> {
    models
        .get(model)
        .or_else(|| models.get(model.rsplit('/').next().unwrap_or(model)))
        .cloned()
}

async fn usage(State(app): State<App>, headers: HeaderMap, Query(q): Query<UsageQuery>) -> ApiResult {
    let ident = require_ident(&app.cfg, &headers)?;
    let days = q.days.clamp(1, 90);
    let cutoff = now() - days * 86400;
    let models = pricing(&app.cfg.pricing);
    let raw = std::fs::read_to_string(app.cfg.usage()).unwrap_or_default();

    #[derive(Default)]
    struct Agg { requests: i64, prompt: i64, completion: i64, cached: i64 }
    let mut agg: BTreeMap<(String, String), Agg> = BTreeMap::new();
    for line in raw.lines() {
        let Ok(v) = serde_json::from_str::<Value>(line) else { continue };
        if v.get("user").and_then(|x| x.as_str()) != Some(ident.user.as_str()) {
            continue;
        }
        let ts = v.get("ts").and_then(|x| x.as_i64()).unwrap_or(0);
        if ts < cutoff {
            continue;
        }
        let day = Local.timestamp_opt(ts, 0).single().map(|d| d.format("%Y-%m-%d").to_string())
            .unwrap_or_default();
        let model = v.get("model").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let a = agg.entry((day, model)).or_default();
        a.requests += 1;
        a.prompt += v.get("prompt").and_then(|x| x.as_i64()).unwrap_or(0);
        a.completion += v.get("completion").and_then(|x| x.as_i64()).unwrap_or(0);
        a.cached += v.get("cached").and_then(|x| x.as_i64()).unwrap_or(0);
    }

    let mut rows: Vec<Value> = Vec::new();
    for ((day, model), a) in agg.into_iter().rev() {
        let (cost, price) = match price_of(&models, &model) {
            Some(p) => {
                let hit = a.cached.min(a.prompt) as f64;
                let miss = (a.prompt - a.cached.max(0).min(a.prompt)) as f64;
                let cache_in = p.cache_in.unwrap_or(p.input * 0.1);
                let buy = (miss * p.input + hit * cache_in + a.completion as f64 * p.out) / 1e6;
                (buy, buy * p.markup.unwrap_or(app.cfg.markup))
            }
            None => (0.0, 0.0),
        };
        rows.push(json!({
            "day": day, "model": model, "requests": a.requests,
            "prompt": a.prompt, "completion": a.completion, "cached": a.cached,
            "cost": (cost * 1e6).round() / 1e6, "price": (price * 1e6).round() / 1e6,
        }));
    }
    Ok(Json(json!({"days": days, "user": ident.user, "quota_per_day": ident.quota, "rows": rows})))
}

// ---------- proxy /v1/* → daemon Python (một origin cho web + API) ----------

const HOP: [&str; 7] = [
    "host", "connection", "content-length", "transfer-encoding", "keep-alive",
    "proxy-authenticate", "upgrade",
];

async fn proxy(
    State(app): State<App>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Body,
) -> Response {
    if valid_session(&app, &headers).await.is_none() {
        return ApiErr::unauthorized("chưa đăng nhập").into_response();
    }
    let path_q = uri.path_and_query().map(|p| p.as_str()).unwrap_or("/");
    let url = format!("{}{}", app.cfg.api_url.trim_end_matches('/'), path_q);

    let mut req = app.http.request(method, &url);
    for (k, v) in headers.iter() {
        let name = k.as_str().to_ascii_lowercase();
        if HOP.contains(&name.as_str()) || name == "accept-encoding" {
            continue; // accept-encoding: tránh nén để stream nguyên trạng
        }
        req = req.header(k, v);
    }
    let stream = body.into_data_stream().map(|r| r.map_err(std::io::Error::other));
    req = req.body(reqwest::Body::wrap_stream(stream));

    let resp = match req.send().await {
        Ok(r) => r,
        Err(e) => {
            let mut r = (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": {"message": format!("API không phản hồi: {e}"), "type": "upstream_error", "code": "bad_gateway"}})),
            )
                .into_response();
            r.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
            return r;
        }
    };

    let status = resp.status();
    let upstream = resp.headers().clone();
    let mut out = Response::new(Body::from_stream(
        resp.bytes_stream().map(|r| r.map_err(std::io::Error::other)),
    ));
    *out.status_mut() = status;
    let h = out.headers_mut();
    for (k, v) in upstream.iter() {
        let name = k.as_str().to_ascii_lowercase();
        if HOP.contains(&name.as_str()) {
            continue;
        }
        h.insert(k, v.clone());
    }
    h.insert(header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    out
}

// ---------- proxy /auth/* → server tổng (chỉ khi master_mode) ----------

async fn auth_proxy(
    State(app): State<App>,
    method: Method,
    uri: Uri,
    h: HeaderMap,
    body: Body,
) -> Response {
    let path_q = uri.path_and_query().map(|p| p.as_str()).unwrap_or("/");
    let url = format!("{}{}", app.cfg.master_url.trim_end_matches('/'), path_q);
    let tok = session_token(&h);
    let bytes = match axum::body::to_bytes(body, 1 << 20).await {
        Ok(b) => b,
        Err(e) => return ApiErr::bad(format!("body lỗi: {e}")).into_response(),
    };
    let mut req = app.http.request(method.clone(), &url).header(header::CONTENT_TYPE, "application/json");
    if !tok.is_empty() {
        req = req.header(header::AUTHORIZATION, format!("Bearer {tok}"));
    }
    let resp = match req.body(bytes.clone()).send().await {
        Ok(r) => r,
        Err(e) => {
            return ApiErr::new(StatusCode::BAD_GATEWAY, format!("không nối được server tổng: {e}"), "upstream")
                .into_response()
        }
    };
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let out_bytes = match resp.bytes().await {
        Ok(b) => b,
        Err(e) => return ApiErr::new(StatusCode::BAD_GATEWAY, e.to_string(), "upstream").into_response(),
    };
    let mut out = Response::new(Body::from(out_bytes.clone()));
    *out.status_mut() = status;
    out.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    out.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    if status == StatusCode::OK && method == Method::POST {
        let fresh = serde_json::from_slice::<Value>(&out_bytes).ok()
            .and_then(|v| v.get("access_token").and_then(|t| t.as_str()).map(String::from));
        let clear = path_q.starts_with("/auth/logout");
        let cookie = if clear {
            "monas_session=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0".to_string()
        } else {
            fresh.map(|t| session_cookie(&t, want_secure(&h))).unwrap_or_default()
        };
        if !cookie.is_empty() {
            if let Ok(v) = HeaderValue::from_str(&cookie) {
                out.headers_mut().insert(header::SET_COOKIE, v);
            }
        }
    }
    out
}

// ---------- app ----------

fn app(state: App) -> Router {
    let master = state.cfg.master_mode();
    let mut r = Router::new()
        .route("/", get(root))
        .route("/login", get(index))
        .route("/chat", get(chat_page))
        .route("/models", get(models_page))
        .route("/models.json", get(models_json))
        .route("/healthz", get(health))
        .route("/configz", get(configz));
    r = if master {
        r.route("/auth", any(auth_proxy)).route("/auth/{*rest}", any(auth_proxy))
    } else {
        r.route("/auth/login", post(login))
            .route("/auth/register", post(register))
            .route("/auth/me", get(me))
            .route("/auth/logout", post(logout))
            .route("/auth/tokens", get(tokens_list).post(tokens_create))
            .route("/auth/tokens/{id}", delete(tokens_revoke))
            .route("/auth/usage", get(usage))
    };
    r.route("/v1", any(proxy))
        .route("/v1/{*rest}", any(proxy))
        .route("/tools/{*rest}", any(proxy))
        .with_state(state)
}

fn watch_parent() {
    // Parent (mn serve) giữ stdin của ta bằng pipe; parent chết — kể cả bị kill cứng —
    // OS đóng pipe → EOF → tự thoát, không để lại process mồ côi.
    if std::env::var("MONAS_PARENT_WATCH").is_err() {
        return;
    }
    std::thread::spawn(|| {
        use std::io::Read;
        let mut buf = [0u8; 64];
        let mut stdin = std::io::stdin();
        loop {
            match stdin.read(&mut buf) {
                Ok(0) | Err(_) => std::process::exit(0),
                Ok(_) => {}
            }
        }
    });
}

#[tokio::main]
async fn main() {
    watch_parent();
    let cfg = Arc::new(Cfg::from_env());
    let addr: SocketAddr = std::env::var("MONAS_WEB_ADDR")
        .unwrap_or_else(|_| "127.0.0.1:8095".into())
        .parse()
        .expect("MONAS_WEB_ADDR không hợp lệ");
    let state = App {
        cfg: cfg.clone(),
        http: reqwest::Client::builder().build().expect("http client"),
        login_guard: Arc::new(Guard::default()),
        ip_guard: Arc::new(Guard::default()),
        reg_guard: Arc::new(Guard::default()),
        sess_cache: Arc::new(Mutex::new(HashMap::new())),
    };
    println!(
        "webd: {} — accounts {} | pricing {} | api {}",
        addr,
        cfg.accounts().display(),
        cfg.pricing.display(),
        cfg.api_url
    );
    let listener = tokio::net::TcpListener::bind(addr).await.expect("bind");
    axum::serve(listener, app(state).into_make_service_with_connect_info::<SocketAddr>())
        .await
        .expect("serve");
}


#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_cfg(tag: &str) -> Cfg {
        let dir = std::env::temp_dir().join(format!("webd-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Cfg {
            home: dir,
            pricing: PathBuf::from("none.json"),
            register_code: String::new(),
            register_quota: 100,
            token_ttl_days: 30,
            markup: 1.25,
            api_url: "http://127.0.0.1:8090".into(),
            master_url: String::new(),
        }
    }

    #[test]
    fn password_hash_matches_python_shape() {
        let h = hash_password("matkhau123");
        let parts: Vec<&str> = h.split('$').collect();
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0], "scrypt");
        assert_eq!(parts[1].len(), 32); // 16 byte salt hex
        assert_eq!(parts[2].len(), 64); // 32 byte hash hex
        assert!(verify_password("matkhau123", &h));
        assert!(!verify_password("sai", &h));
    }

    #[test]
    fn token_issue_identity_revoke() {
        let cfg = tmp_cfg("token");
        let mut acc = Accounts::default();
        acc.users.insert(
            "alice".into(),
            User { pw: hash_password("matkhau123"), quota_per_day: 42, created: now(),
                   disabled: false, extra: Map::new() },
        );
        write_accounts(&cfg.accounts(), &acc).unwrap();
        let token = issue_token(&mut acc, "alice", 30, "t1");
        write_accounts(&cfg.accounts(), &acc).unwrap();
        assert!(token.starts_with("mn-"));
        let ident = identity(&cfg, &token).expect("token phải resolve");
        assert_eq!((ident.user.as_str(), ident.quota), ("alice", 42));
        assert!(identity(&cfg, "mn-sai").is_none());
        let mut acc2 = read_accounts(&cfg.accounts());
        acc2.tokens.clear();
        write_accounts(&cfg.accounts(), &acc2).unwrap();
        assert!(identity(&cfg, &token).is_none());
    }

    #[test]
    fn session_token_prefers_bearer_falls_back_to_cookie() {
        let mut h = HeaderMap::new();
        assert_eq!(session_token(&h), "");
        h.insert(header::COOKIE, HeaderValue::from_static("a=1; monas_session=mn-abc; b=2"));
        assert_eq!(session_token(&h), "mn-abc");
        h.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer mn-xyz"));
        assert_eq!(session_token(&h), "mn-xyz");
    }

    #[test]
    fn master_mode_env_switch() {
        unsafe { std::env::set_var("MONAS_MASTER_URL", "self") };
        assert!(!Cfg::from_env().master_mode());
        unsafe { std::env::set_var("MONAS_MASTER_URL", "https://monas.io.vn") };
        assert!(Cfg::from_env().master_mode());
        unsafe { std::env::remove_var("MONAS_MASTER_URL") };
        assert!(Cfg::from_env().master_mode()); // mặc định trỏ server tổng
    }

    #[test]
    fn session_cookie_shape() {
        assert!(session_cookie("mn-1", false).starts_with("monas_session=mn-1; HttpOnly"));
        assert!(!session_cookie("mn-1", false).contains("Secure"));
        assert!(session_cookie("mn-1", true).contains("; Secure"));
    }

    #[test]
    fn accounts_roundtrip_preserves_unknown_fields() {
        let cfg = tmp_cfg("roundtrip");
        std::fs::write(
            cfg.accounts(),
            r#"{"users":{"a":{"pw":"scrypt$00$00","quota_per_day":5,"future_field":true}},
                "tokens":{},"schema":2}"#,
        )
        .unwrap();
        let acc = read_accounts(&cfg.accounts());
        assert_eq!(acc.users.get("a").unwrap().quota_per_day, 5);
        write_accounts(&cfg.accounts(), &acc).unwrap();
        let raw = std::fs::read_to_string(cfg.accounts()).unwrap();
        assert!(raw.contains("future_field"));
        assert!(raw.contains("\"schema\""));
    }

}
