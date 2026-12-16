use axum::{extract::State, response::Response};

use crate::{config::AppState, providers::openai};

pub async fn list_models(State(state): State<AppState>) -> Response {
    match openai::list_models(&state).await {
        Err(err) => super::bad_gateway(err),
        Ok(upstream) => super::buffered_response(upstream).await,
    }
}
