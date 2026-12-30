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

#[derive(serde::Deserialize)]
struct StreamingChatCompletionResponse {
    choices: Option<Vec<StreamingChoice>>,
    error: Option<ProviderErrorDetails>,
}

#[derive(serde::Deserialize)]
struct StreamingChoice {
    delta: Option<StreamingDelta>,
}

#[derive(serde::Deserialize)]
struct StreamingDelta {
    content: Option<String>,
}

#[derive(serde::Deserialize)]
struct ProviderErrorDetails {
    message: Option<String>,
}

#[derive(Debug)]
enum SseEvent {
    Content(Value),
    Empty,
    Done,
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

fn parse_next_sse_event(buffer: &mut Vec<u8>) -> Option<Result<SseEvent>> {
    let lf_separator = buffer.windows(2).position(|window| window == b"\n\n");
    let crlf_separator = buffer.windows(4).position(|window| window == b"\r\n\r\n");
    let (separator, separator_len) = match (lf_separator, crlf_separator) {
        (Some(lf), Some(crlf)) if crlf < lf => (crlf, 4),
        (Some(lf), _) => (lf, 2),
        (None, Some(crlf)) => (crlf, 4),
        (None, None) => return None,
    };
    let event_bytes: Vec<u8> = buffer.drain(..separator + separator_len).collect();
    let event = match String::from_utf8(event_bytes[..separator].to_vec()) {
        Ok(event) => event,
        Err(error) => return Some(Err(anyhow::anyhow!("Invalid UTF-8 in SSE event: {}", error))),
    };
    let data = event
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .map(|line| line.strip_prefix(' ').unwrap_or(line))
        .collect::<Vec<_>>()
        .join("\n");
    let data = data.trim();

    if data.is_empty() {
        return Some(Ok(SseEvent::Empty));
    }
    if data == "[DONE]" {
        return Some(Ok(SseEvent::Done));
    }

    let chunk = match serde_json::from_str::<StreamingChatCompletionResponse>(data) {
        Ok(chunk) => chunk,
        Err(error) => {
            return Some(Err(anyhow::anyhow!(
                "Failed to parse streaming SSE data: {}",
                error
            )))
        }
    };
    if let Some(error) = chunk.error {
        return Some(Err(anyhow::anyhow!(
            "LLM API stream error: {}",
            error
                .message
                .unwrap_or_else(|| "unknown streaming error".to_string())
        )));
    }

    let content = chunk
        .choices
        .unwrap_or_default()
        .into_iter()
        .filter_map(|choice| choice.delta)
        .filter_map(|delta| delta.content)
        .collect::<String>();
    if content.is_empty() {
        Some(Ok(SseEvent::Empty))
    } else {
        Some(Ok(SseEvent::Content(serde_json::json!({
            "type": "content",
            "data": content
        }))))
    }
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
            .context("Failed to send request to OpenAI API")?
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
        
        // Decode OpenAI-compatible server-sent events incrementally. Network chunks
        // may contain multiple events or only part of one event.
        let stream = futures_util::stream::unfold(
            (response.bytes_stream(), Vec::new(), false),
            |(mut source, mut buffer, mut done)| async move {
                loop {
                    if let Some(event) = parse_next_sse_event(&mut buffer) {
                        match event {
                            Ok(SseEvent::Content(value)) => {
                                return Some((Ok(value), (source, buffer, done)));
                            }
                            Ok(SseEvent::Empty) => continue,
                            Ok(SseEvent::Done) => {
                                done = true;
                                buffer.clear();
                                continue;
                            }
                            Err(error) => {
                                done = true;
                                return Some((Err(error), (source, buffer, done)));
                            }
                        }
                    }

                    if done {
                        return None;
                    }

                    match source.next().await {
                        Some(Ok(bytes)) => buffer.extend_from_slice(&bytes),
                        Some(Err(error)) => {
                            done = true;
                            return Some((
                                Err(anyhow::anyhow!(
                                    "Failed to read streaming response: {}",
                                    error
                                )),
                                (source, buffer, done),
                            ));
                        }
                        None => {
                            done = true;
                            if !buffer.is_empty() {
                                buffer.extend_from_slice(b"\n\n");
                            }
                        }
                    }
                }
            },
        );
        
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
    use futures_util::StreamExt;
    use serde_json::json;
    use std::net::SocketAddr;
    use std::path::PathBuf;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    async fn read_http_request(socket: &mut TcpStream) {
        let mut request = Vec::new();
        let mut buffer = [0_u8; 1024];
        loop {
            let bytes_read = socket.read(&mut buffer).await.unwrap();
            if bytes_read == 0 {
                return;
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
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            if request.len() >= header_end + content_length {
                return;
            }
        }
    }

    async fn spawn_sse_server() -> (SocketAddr, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            read_http_request(&mut socket).await;
            let body = concat!(
                "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\n",
                "data: [DONE]\n\n"
            );
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
            socket.shutdown().await.unwrap();
        });
        (address, server)
    }

    fn stream_test_program(base_url: String) -> (LLMProgram, PathBuf) {
        let mut tera = Tera::default();
        tera.add_raw_template("template", "Hello {{ name }}").unwrap();
        let logger_path = std::env::temp_dir().join(format!(
            "llmprogram-stream-sse-{}.db",
            uuid::Uuid::new_v4()
        ));
        let logger = SQLiteLogger::new(logger_path.to_str().unwrap()).unwrap();
        let analytics_engine = AnalyticsEngine::new(":memory:").unwrap();
        let config = ProgramConfig {
            name: "stream-sse-test".to_string(),
            description: "Streaming SSE test".to_string(),
            version: "1.0.0".to_string(),
            model: ModelConfig {
                provider: "openai".to_string(),
                name: "test-model".to_string(),
                temperature: 0.0,
                max_tokens: 32,
                response_format: "json_object".to_string(),
            },
            system_prompt: "Return JSON.".to_string(),
            input_schema: json!({"type": "object"}),
            output_schema: json!({"type": "object"}),
            template: "Hello {{ name }}".to_string(),
            database: DatabaseConfig::default(),
        };
        let program = LLMProgram {
            program_path: "stream-sse-test.yaml".to_string(),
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

    #[test]
    fn parses_split_and_coalesced_sse_events_until_done() {
        let split_event = b"data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n";
        let coalesced_events = b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\ndata: [DONE]\n\n";
        let split_at = split_event.len() / 2;
        let mut buffer = split_event[..split_at].to_vec();

        assert!(parse_next_sse_event(&mut buffer).is_none());
        buffer.extend_from_slice(&split_event[split_at..]);
        buffer.extend_from_slice(coalesced_events);

        let mut content = String::new();
        let mut saw_done = false;
        while let Some(event) = parse_next_sse_event(&mut buffer) {
            match event.unwrap() {
                SseEvent::Content(value) => {
                    content.push_str(value["data"].as_str().unwrap());
                }
                SseEvent::Empty => {}
                SseEvent::Done => saw_done = true,
            }
        }

        assert_eq!(content, "Hello");
        assert!(saw_done);
        assert!(buffer.is_empty());
    }

    #[test]
    fn streaming_error_event_is_returned_as_an_error() {
        let mut buffer =
            b"data: {\"error\":{\"message\":\"rate limit exceeded\"}}\n\n".to_vec();

        let error = parse_next_sse_event(&mut buffer).unwrap().unwrap_err();

        assert_eq!(error.to_string(), "LLM API stream error: rate limit exceeded");
    }

    #[test]
    fn parses_crlf_sse_delimiters() {
        let mut buffer =
            b"data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\r\n\r\n".to_vec();

        let event = parse_next_sse_event(&mut buffer).unwrap().unwrap();
        let SseEvent::Content(value) = event else {
            panic!("expected a content event");
        };
        assert_eq!(value["data"], "ok");
    }

    #[tokio::test]
    async fn stream_decodes_sse_response_from_loopback_server() {
        let (address, server) = spawn_sse_server().await;
        let (program, logger_path) =
            stream_test_program(format!("http://{address}/v1/chat/completions"));
        let inputs = HashMap::from([(String::from("name"), json!("Ada"))]);
        let stream = program.stream(&inputs).await.unwrap();
        futures_util::pin_mut!(stream);

        let mut content = String::new();
        while let Some(item) = stream.next().await {
            let value = item.unwrap();
            content.push_str(value["data"].as_str().unwrap());
        }

        assert_eq!(content, "Hello");
        drop(program);
        std::fs::remove_file(logger_path).unwrap();
        server.await.unwrap();
    }
}
