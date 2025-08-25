use axum::{
    routing::post,
    Json, Router,
};
use serde_json::Value;
use std::net::SocketAddr;

#[derive(serde::Deserialize)]
struct ChatCompletionRequest {
    model: String,
    messages: Vec<Message>,
    temperature: f32,
    max_tokens: u32,
}

#[derive(serde::Deserialize, serde::Serialize)]
struct Message {
    role: String,
    content: String,
}

#[derive(serde::Serialize)]
struct ChatCompletionResponse {
    choices: Vec<Choice>,
    usage: Usage,
}

#[derive(serde::Serialize)]
struct Choice {
    message: Message,
}

#[derive(serde::Serialize)]
struct Usage {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
}

async fn chat_completions(
    Json(_payload): Json<Value>,
) -> Json<ChatCompletionResponse> {
    let response = ChatCompletionResponse {
        choices: vec![
            Choice {
                message: Message {
                    role: "assistant".to_string(),
                    content: "{\n  \"sentiment\": \"positive\",\n  \"score\": 0.8\n}".to_string(),
                },
            }
        ],
        usage: Usage {
            prompt_tokens: 20,
            completion_tokens: 10,
            total_tokens: 30,
        },
    };
    
    Json(response)
}

#[tokio::main]
async fn main() {
    // Build our application with a route
    let app = Router::new()
        .route("/v1/chat/completions", post(chat_completions));

    // Run our application
    let addr = SocketAddr::from(([127, 0, 0, 1], 3000));
    println!("Mock OpenAI server listening on {}", addr);
    
    axum::Server::bind(&addr)
        .serve(app.into_make_service())
        .await
        .unwrap();
}