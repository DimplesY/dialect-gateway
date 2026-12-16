use std::time::Duration;

#[derive(Clone, Debug)]
pub struct AppConfig {
    /// Version-pinned upstream root, e.g. `https://api.openai.com/v1`.
    pub openai_base_url: String,
    pub openai_api_key: Option<String>,
    /// Version-pinned upstream root, e.g. `https://api.anthropic.com/v1`.
    pub anthropic_base_url: String,
    pub anthropic_api_key: Option<String>,
    /// Version-pinned upstream root, e.g. `https://generativelanguage.googleapis.com/v1beta`.
    pub gemini_base_url: String,
    pub gemini_api_key: Option<String>,
}

fn env_base_url(var: &str, default: &str) -> String {
    std::env::var(var)
        .unwrap_or_else(|_| default.to_string())
        .trim_end_matches('/')
        .to_string()
}

fn env_secret(var: &str) -> Option<String> {
    std::env::var(var).ok().filter(|key| !key.is_empty())
}

impl AppConfig {
    pub fn from_env() -> Self {
        // Load `.env` (searched from the working directory upward) if
        // present; variables already set in the real environment win.
        let _ = dotenvy::dotenv();
        Self {
            openai_base_url: env_base_url("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            openai_api_key: env_secret("OPENAI_API_KEY"),
            anthropic_base_url: env_base_url("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1"),
            anthropic_api_key: env_secret("ANTHROPIC_API_KEY"),
            gemini_base_url: env_base_url(
                "GEMINI_BASE_URL",
                "https://generativelanguage.googleapis.com/v1beta",
            ),
            gemini_api_key: env_secret("GEMINI_API_KEY").or_else(|| env_secret("GOOGLE_API_KEY")),
        }
    }
}

#[derive(Clone)]
pub struct AppState {
    pub config: AppConfig,
    pub http: reqwest::Client,
}

impl AppState {
    pub fn try_new(config: AppConfig) -> Result<Self, reqwest::Error> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .build()?;
        Ok(Self { config, http })
    }

    pub fn new(config: AppConfig) -> Self {
        Self::try_new(config).expect("failed to build HTTP client")
    }

    pub fn try_from_env() -> Result<Self, reqwest::Error> {
        Self::try_new(AppConfig::from_env())
    }

    pub fn from_env() -> Self {
        Self::try_from_env().expect("failed to build HTTP client")
    }
}
