use crate::core::config::ProgramConfig;
use crate::core::logger::SQLiteLogger;
use crate::analytics::AnalyticsEngine;
use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use tera::{Context, Tera};
use jsonschema::JSONSchema;
use reqwest::Client;
use std::env;
use redis::Client as RedisClient;
use redis::AsyncCommands;
use std::time::Instant;
use futures_util::StreamExt;
use anyhow::{Result, Context as AnyhowContext};

// OpenAI API request/response structures
#[derive(serde::Serialize)]
struct ChatCompletionRequest {
    model: String,
    messages: Vec<ChatMessage>,
    temperature: f32,
    max_tokens: u32,
    response_format: ResponseFormat,
    stream: bool,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct ChatMessage {
    role: String,
    content: String,
}

#[derive(serde::Serialize)]
struct ResponseFormat {
    #[serde(rename = "type")]
    format_type: String,
}

#[derive(serde::Deserialize)]
struct ChatCompletionResponse {
    choices: Vec<Choice>,
    usage: Option<Usage>,
}

#[derive(serde::Deserialize, serde::Serialize)]
struct Choice {
    message: ChatMessage,
    delta: Option<ChatMessage>,
}

#[derive(serde::Deserialize, serde::Serialize)]
struct Usage {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
}

#[derive(serde::Deserialize)]
struct ProviderErrorEnvelope {
    error: Option<ProviderErrorDetails>,
}

#[derive(serde::Deserialize)]
struct ProviderErrorDetails {
    message: Option<String>,
}

fn provider_api_error(status: reqwest::StatusCode, body: &str) -> anyhow::Error {
    let message = serde_json::from_str::<ProviderErrorEnvelope>(body)
        .ok()
        .and_then(|response| response.error)
        .and_then(|error| error.message)
        .filter(|message| !message.trim().is_empty())
        .or_else(|| {
            let body = body.trim();
            (!body.is_empty()).then(|| body.to_string())
        })
        .unwrap_or_else(|| "request failed without an error message".to_string());
    let reason = status.canonical_reason().unwrap_or("Unknown Status");

    anyhow::anyhow!("LLM API returned {} {}: {}", status.as_u16(), reason, message)
}

pub struct LLMProgram {
    pub program_path: String,
    pub config: ProgramConfig,
    tera: Tera,
    client: Client,
    api_key: String,
    base_url: String,
    redis_client: Option<RedisClient>,
    enable_cache: bool,
    logger: SQLiteLogger,
    analytics_engine: AnalyticsEngine,
}

impl LLMProgram {
    pub fn new(program_path: &str) -> Result<Self> {
        Self::new_with_options(program_path, None, None, true, "redis://localhost:6379")
    }

    pub fn new_with_options(
        program_path: &str,
        api_key: Option<String>,
        base_url: Option<String>,
        enable_cache: bool,
        redis_url: &str,
    ) -> Result<Self> {
        let config = Self::load_config(program_path)?;
        let mut tera = Tera::default();
        // Pre-add the template to avoid adding it during rendering
        tera.add_raw_template("template", &config.template)
            .map_err(|e| anyhow::anyhow!("Failed to add template to Tera: {}", e))?;
        
        // Get API key from parameter, environment or default
        let api_key = api_key
            .or_else(|| env::var("OPENAI_API_KEY").ok())
            .unwrap_or_else(|| "YOUR_API_KEY_HERE".to_string());
        
        // Set base URL from parameter, environment or default to OpenAI
        let base_url = base_url
            .unwrap_or_else(|| "https://api.openai.com/v1/chat/completions".to_string());
        
        // Create Redis client if caching is enabled
        let redis_client = if enable_cache {
            Some(RedisClient::open(redis_url)
                .map_err(|e| anyhow::anyhow!("Failed to connect to Redis: {}", e))?)
        } else {
            None
        };
        
        // Create logger
        let db_path = config.database.path.clone().unwrap_or_else(|| {
            // Default to program_path with .db extension
            let mut path = program_path.to_string();
            if let Some(dot_idx) = path.rfind('.') {
                path.truncate(dot_idx);
            }
            format!("{}.db", path)
        });
        let logger = SQLiteLogger::new(&db_path)
            .context("Failed to create logger")?;
        
        // Create analytics engine
        let analytics_engine = AnalyticsEngine::new("llmprogram_analytics.db")
            .context("Failed to create analytics engine")?;
        
        Ok(LLMProgram {
            program_path: program_path.to_string(),
            config,
            tera,
            client: Client::new(),
            api_key,
            base_url,
            redis_client,
            enable_cache,
            logger,
            analytics_engine,
        })
    }

    fn load_config(program_path: &str) -> Result<ProgramConfig> {
        let content = fs::read_to_string(program_path)
            .context("Failed to read program file")?;
        let config: ProgramConfig = serde_yaml::from_str(&content)
            .context("Failed to parse YAML configuration")?;
        Ok(config)
    }

    pub fn validate_input(&self, input: &Value) -> Result<(), Vec<String>> {
        let schema = JSONSchema::compile(&self.config.input_schema)
            .map_err(|e| vec![format!("Schema compilation error: {:?}", e)])?;
        
        let result: Result<(), Vec<String>> = match schema.validate(input) {
            Ok(_) => Ok(()),
            Err(errors) => {
                let error_messages: Vec<String> = errors
                    .into_iter()
                    .map(|e| format!("Validation error: {}", e))
                    .collect();
                Err(error_messages)
            }
        };
        
        result
    }

    pub fn validate_output(&self, output: &Value) -> Result<(), Vec<String>> {
        let schema = JSONSchema::compile(&self.config.output_schema)
            .map_err(|e| vec![format!("Schema compilation error: {:?}", e)])?;
        
        let result: Result<(), Vec<String>> = match schema.validate(output) {
            Ok(_) => Ok(()),
            Err(errors) => {
                let error_messages: Vec<String> = errors
                    .into_iter()
                    .map(|e| format!("Validation error: {}", e))
                    .collect();
                Err(error_messages)
            }
        };
        
        result
    }

    pub fn render_template(&self, context: &Context) -> Result<String> {
        let rendered = self.tera.render("template", context)
            .map_err(|e| anyhow::anyhow!("Template rendering failed: {}", e))?;
        Ok(rendered)
    }

    fn generate_cache_key(&self, user_prompt: &str, _inputs: &HashMap<String, Value>) -> String {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        
        let mut hasher = DefaultHasher::new();
        user_prompt.hash(&mut hasher);
        format!("{:x}", hasher.finish())
    }

    async fn get_from_cache(&self, cache_key: &str) -> Result<Option<Value>> {
        if !self.enable_cache || self.redis_client.is_none() {
            return Ok(None);
        }
        
        let mut conn = self.redis_client.as_ref().unwrap().get_async_connection().await
            .map_err(|e| anyhow::anyhow!("Failed to get Redis connection: {}", e))?;
        let cached: Option<String> = conn.get(cache_key).await
            .map_err(|e| anyhow::anyhow!("Failed to get value from Redis: {}", e))?;
        
        if let Some(cached_str) = cached {
            let cached_value: Value = serde_json::from_str(&cached_str)
                .context("Failed to parse cached value as JSON")?;
            Ok(Some(cached_value))
        } else {
            Ok(None)
        }
    }

    async fn save_to_cache(&self, cache_key: &str, value: &Value) -> Result<()> {
        if !self.enable_cache || self.redis_client.is_none() {
            return Ok(());
        }
        
        let mut conn = self.redis_client.as_ref().unwrap().get_async_connection().await
            .map_err(|e| anyhow::anyhow!("Failed to get Redis connection: {}", e))?;
        let value_str = serde_json::to_string(value)
            .context("Failed to serialize value to JSON")?;
        // Cache for 1 hour (3600 seconds)
        let _: () = conn.set_ex(cache_key, value_str, 3600).await
            .map_err(|e| anyhow::anyhow!("Failed to set value in Redis: {}", e))?;
        Ok(())
    }

    pub async fn run(&self, inputs: &HashMap<String, Value>) -> Result<Value> {
        let start_time = Instant::now();
        
        // Convert HashMap to Value for validation
        let input_value = serde_json::to_value(inputs)
            .context("Failed to convert inputs to JSON value")?;
        
        // Validate input
        self.validate_input(&input_value)
            .map_err(|errors| anyhow::anyhow!("Input validation failed: {:?}", errors))?;
        
        // Create context for template rendering
        let mut context = Context::new();
        for (key, value) in inputs {
            context.insert(key, &value);
        }
        
        // Render template
        let user_prompt = self.render_template(&context)?;
        
        // Generate cache key
        let cache_key = self.generate_cache_key(&user_prompt, inputs);
        
        // Try to get from cache first
        let cache_hit = if let Some(cached_result) = self.get_from_cache(&cache_key).await? {
            let execution_time = start_time.elapsed().as_secs_f64();
            let execution_time_ms = (execution_time * 1000.0) as u32;
            
            // Log the cached execution
            let response_metadata = serde_json::json!({
                "cache_hit": true,
                "cache_source": "redis"
            });
            
            self.logger.log_execution(
                &input_value,
                &cached_result,
                &user_prompt,
                &serde_json::to_string(&cached_result)
                    .context("Failed to serialize cached result")?,
                &self.config.version,
                &response_metadata,
                execution_time,
            ).context("Failed to log cached execution")?;
            
            // Track analytics for cache hit
            let program_name = std::path::Path::new(&self.program_path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown");
                
            self.analytics_engine.track_llm_call(
                program_name,
                &self.config.model.name,
                None,
                None,
                None,
                execution_time_ms,
                true,
                "unknown",
            ).context("Failed to track LLM call analytics")?;
            
            self.analytics_engine.track_program_usage(
                program_name,
                execution_time_ms,
                true,
                None,
                "unknown",
                &serde_json::to_string(&input_value)
                    .context("Failed to serialize input params")?,
            ).context("Failed to track program usage analytics")?;
            
            return Ok(cached_result);
        } else {
            false
        };
        
        // Prepare API request
        let request = ChatCompletionRequest {
            model: self.config.model.name.clone(),
            messages: vec![
                ChatMessage {
                    role: "system".to_string(),
                    content: self.config.system_prompt.clone(),
                },
                ChatMessage {
                    role: "user".to_string(),
                    content: user_prompt.clone(),
                },
            ],
            temperature: self.config.model.temperature,
            max_tokens: self.config.model.max_tokens,
            response_format: ResponseFormat {
                format_type: self.config.model.response_format.clone(),
            },
            stream: false,
        };
        
        // Make API call
        let response = self.client
            .post(&self.base_url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .json(&request)
            .send()
            .await
            .context("Failed to send request to OpenAI API")?;

        let status = response.status();
        if !status.is_success() {
            let body = response
                .text()
                .await
                .context("Failed to read error response from OpenAI API")?;
            return Err(provider_api_error(status, &body));
        }

        let response = response
            .json::<ChatCompletionResponse>()
            .await
            .context("Failed to parse response from OpenAI API")?;
        
        // Parse response content as JSON
        let content = &response.choices[0].message.content;
        let response_json: Value = serde_json::from_str(content)
            .context("Failed to parse response content as JSON")?;
        
        // Validate output
        self.validate_output(&response_json)
            .map_err(|errors| anyhow::anyhow!("Output validation failed: {:?}", errors))?;
        
        // Save to cache
        self.save_to_cache(&cache_key, &response_json).await?;
        
        // Log the execution
        let execution_time = start_time.elapsed().as_secs_f64();
        let execution_time_ms = (execution_time * 1000.0) as u32;
        let response_metadata = serde_json::json!({
            "cache_hit": cache_hit,
            "usage": response.usage
        });
        
        self.logger.log_execution(
            &input_value,
            &response_json,
            &user_prompt,
            content,
            &self.config.version,
            &response_metadata,
            execution_time,
        ).context("Failed to log execution")?;
        
        // Track analytics
        let program_name = std::path::Path::new(&self.program_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown");
            
        if let Some(usage) = &response.usage {
            // Track LLM call and token usage
            self.analytics_engine.track_llm_call(
                program_name,
                &self.config.model.name,
                Some(usage.prompt_tokens),
                Some(usage.completion_tokens),
                Some(usage.total_tokens),
                execution_time_ms,
                false,
                "unknown",
            ).context("Failed to track LLM call analytics")?;
            
            // Calculate cost estimate (simplified)
            // GPT-4 pricing as of 2023: $0.03/1K prompt tokens, $0.06/1K completion tokens
            let cost_estimate = (usage.prompt_tokens as f64 / 1000.0) * 0.03 +
                (usage.completion_tokens as f64 / 1000.0) * 0.06;
            
            self.analytics_engine.track_token_usage(
                program_name,
                &self.config.model.name,
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens,
                "unknown",
                cost_estimate,
            ).context("Failed to track token usage analytics")?;
        }
        
        // Track program usage
        self.analytics_engine.track_program_usage(
            program_name,
            execution_time_ms,
            true,
            None,
            "unknown",
            &serde_json::to_string(&input_value)
                .context("Failed to serialize input params")?,
        ).context("Failed to track program usage analytics")?;
        
        Ok(response_json)
    }
    
    pub async fn stream(
        &self,
        inputs: &HashMap<String, Value>,
    ) -> Result<impl futures_util::Stream<Item = Result<Value>>> {
        // Convert HashMap to Value for validation
        let input_value = serde_json::to_value(inputs)
            .context("Failed to convert inputs to JSON value")?;
        
        // Validate input
        self.validate_input(&input_value)
            .map_err(|errors| anyhow::anyhow!("Input validation failed: {:?}", errors))?;
        
        // Create context for template rendering
        let mut context = Context::new();
        for (key, value) in inputs {
            context.insert(key, &value);
        }
        
        // Render template
        let user_prompt = self.render_template(&context)?;
        
        // Prepare API request with streaming enabled
        let request = ChatCompletionRequest {
            model: self.config.model.name.clone(),
            messages: vec![
                ChatMessage {
                    role: "system".to_string(),
                    content: self.config.system_prompt.clone(),
                },
                ChatMessage {
                    role: "user".to_string(),
                    content: user_prompt.clone(),
                },
            ],
            temperature: self.config.model.temperature,
            max_tokens: self.config.model.max_tokens,
            response_format: ResponseFormat {
                format_type: self.config.model.response_format.clone(),
            },
            stream: true,
        };
        
        // Make streaming API call
        let response = self.client
            .post(&self.base_url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .json(&request)
            .send()
            .await
            .context("Failed to send request to OpenAI API")?;

        let status = response.status();
        if !status.is_success() {
            let body = response
                .text()
                .await
                .context("Failed to read error response from OpenAI API")?;
            return Err(provider_api_error(status, &body));
        }
        
        // Create a stream from the response
        let stream = response.bytes_stream()
            .map(|result| {
                match result {
                    Ok(bytes) => {
                        // Try to parse as JSON
                        match serde_json::from_slice::<ChatCompletionResponse>(&bytes) {
                            Ok(response) => {
                                if let Some(delta) = response.choices.first().and_then(|c| c.delta.as_ref()) {
                                    Ok(serde_json::json!({
                                        "type": "content",
                                        "data": delta.content
                                    }))
                                } else {
                                    Err(anyhow::anyhow!("Invalid response format"))
                                }
                            }
                            Err(_) => {
                                // If not valid JSON, return as raw content
                                Ok(serde_json::json!({
                                    "type": "raw",
                                    "data": String::from_utf8_lossy(&bytes)
                                }))
                            }
                        }
                    }
                    Err(e) => Err(anyhow::anyhow!(e)),
                }
            });
        
        Ok(stream)
    }
    
    pub async fn batch_process(
        &self,
        inputs_list: &[HashMap<String, Value>],
    ) -> Result<Vec<Value>> {
        use futures_util::stream::{self, StreamExt};
        
        // Process inputs in parallel with a maximum of 4 concurrent requests
        let results: Vec<Result<Value>> = stream::iter(inputs_list)
            .map(|inputs| self.run(inputs))
            .buffer_unordered(4)
            .collect()
            .await;
        
        // Collect results, propagating any errors
        let mut final_results = Vec::new();
        for result in results {
            final_results.push(result?);
        }
        
        Ok(final_results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::config::{DatabaseConfig, ModelConfig};
    use serde_json::json;
    use std::net::SocketAddr;
    use std::path::PathBuf;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn spawn_error_server(
        status_line: &str,
        body: &str,
    ) -> (SocketAddr, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        let status_line = status_line.to_string();
        let body = body.to_string();

        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buffer = [0_u8; 1024];
            loop {
                let bytes_read = socket.read(&mut buffer).await.unwrap();
                if bytes_read == 0 {
                    break;
                }
                request.extend_from_slice(&buffer[..bytes_read]);

                let Some(header_end) = request.windows(4).position(|window| window == b"\r\n\r\n")
                else {
                    continue;
                };
                let header_end = header_end + 4;
                let content_length = String::from_utf8_lossy(&request[..header_end])
                    .lines()
                    .find_map(|line| {
                        line.strip_prefix("Content-Length:")
                            .and_then(|value| value.trim().parse::<usize>().ok())
                    })
                    .unwrap_or(0);
                if request.len() >= header_end + content_length {
                    break;
                }
            }

            let response = format!(
                "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
            socket.shutdown().await.unwrap();
        });

        (address, server)
    }

    fn test_program(base_url: String) -> (LLMProgram, PathBuf) {
        let mut tera = Tera::default();
        tera.add_raw_template("template", "Hello {{ name }}").unwrap();

        let logger_path = std::env::temp_dir().join(format!(
            "llmprogram-api-error-{}.db",
            uuid::Uuid::new_v4()
        ));
        let logger = SQLiteLogger::new(logger_path.to_str().unwrap()).unwrap();
        let analytics_engine = AnalyticsEngine::new(":memory:").unwrap();
        let config = ProgramConfig {
            name: "api-error-test".to_string(),
            description: "API error handling test".to_string(),
            version: "1.0.0".to_string(),
            model: ModelConfig {
                provider: "openai".to_string(),
                name: "test-model".to_string(),
                temperature: 0.0,
                max_tokens: 32,
                response_format: "json_object".to_string(),
            },
            system_prompt: "Return JSON.".to_string(),
            input_schema: json!({
                "type": "object",
                "required": ["name"],
                "properties": {"name": {"type": "string"}}
            }),
            output_schema: json!({"type": "object"}),
            template: "Hello {{ name }}".to_string(),
            database: DatabaseConfig::default(),
        };

        let program = LLMProgram {
            program_path: "api-error-test.yaml".to_string(),
            config,
            tera,
            client: Client::new(),
            api_key: "test-key".to_string(),
            base_url,
            redis_client: None,
            enable_cache: false,
            logger,
            analytics_engine,
        };

        (program, logger_path)
    }

    fn test_inputs() -> HashMap<String, Value> {
        HashMap::from([(String::from("name"), json!("Ada"))])
    }

    #[tokio::test]
    async fn run_reports_provider_http_status_and_message() {
        let (address, server) = spawn_error_server(
            "401 Unauthorized",
            r#"{"error":{"message":"Incorrect API key provided"}}"#,
        )
        .await;
        let (program, logger_path) =
            test_program(format!("http://{address}/v1/chat/completions"));

        let error = program.run(&test_inputs()).await.unwrap_err();
        let error_message = error.to_string();
        assert!(error_message.contains("401"), "unexpected error: {error_message}");
        assert!(
            error_message.contains("Incorrect API key provided"),
            "unexpected error: {error_message}"
        );

        drop(program);
        std::fs::remove_file(logger_path).unwrap();
        server.await.unwrap();
    }

    #[tokio::test]
    async fn stream_reports_provider_http_status_and_message() {
        let (address, server) = spawn_error_server(
            "429 Too Many Requests",
            r#"{"error":{"message":"Rate limit exceeded"}}"#,
        )
        .await;
        let (program, logger_path) =
            test_program(format!("http://{address}/v1/chat/completions"));

        let error = match program.stream(&test_inputs()).await {
            Ok(_) => panic!("expected the provider error to be returned"),
            Err(error) => error,
        };
        let error_message = error.to_string();
        assert!(error_message.contains("429"), "unexpected error: {error_message}");
        assert!(
            error_message.contains("Rate limit exceeded"),
            "unexpected error: {error_message}"
        );

        drop(program);
        std::fs::remove_file(logger_path).unwrap();
        server.await.unwrap();
    }
}
