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
use std::sync::Mutex;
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

fn env_logging_enabled() -> bool {
    env::var("LLMPROGRAM_LOG")
        .map(|value| !value.trim().eq_ignore_ascii_case("off"))
        .unwrap_or(true)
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
    logger: Option<SQLiteLogger>,
    analytics_engine: Mutex<Option<AnalyticsEngine>>,
    logging_enabled: bool,
    log_prompts: bool,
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
        
        let logging_enabled = config.database.enabled && env_logging_enabled();
        let log_prompts = config.database.log_prompts;

        // Create logger only when local logging is enabled. Constructing an
        // LLMProgram must not create a database as a side effect of parsing a
        // configuration that opted out of persistence.
        let db_path = config.database.path.clone().unwrap_or_else(|| {
            // Default to program_path with .db extension
            let mut path = program_path.to_string();
            if let Some(dot_idx) = path.rfind('.') {
                path.truncate(dot_idx);
            }
            format!("{}.db", path)
        });
        let logger = if logging_enabled {
            Some(
                SQLiteLogger::new(&db_path, log_prompts)
                    .context("Failed to create logger")?,
            )
        } else {
            None
        };
        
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
            analytics_engine: Mutex::new(None),
            logging_enabled,
            log_prompts,
        })
    }

    fn with_analytics<F>(&self, operation: F) -> Result<()>
    where
        F: FnOnce(&AnalyticsEngine) -> Result<()>,
    {
        let mut analytics_engine = self
            .analytics_engine
            .lock()
            .map_err(|_| anyhow::anyhow!("Analytics engine lock was poisoned"))?;

        if analytics_engine.is_none() {
            *analytics_engine = Some(
                AnalyticsEngine::new("llmprogram_analytics.db")
                    .context("Failed to create analytics engine")?,
            );
        }

        operation(
            analytics_engine
                .as_ref()
                .expect("analytics engine initialized before operation"),
        )
    }

    fn analytics_input_params(&self, input: &Value) -> Result<String> {
        if self.log_prompts {
            serde_json::to_string(input).context("Failed to serialize input params")
        } else {
            Ok(String::new())
        }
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
            
            if let Some(logger) = &self.logger {
                // Log the cached execution
                let response_metadata = serde_json::json!({
                    "cache_hit": true,
                    "cache_source": "redis"
                });

                logger
                    .log_execution(
                        &input_value,
                        &cached_result,
                        &user_prompt,
                        &serde_json::to_string(&cached_result)
                            .context("Failed to serialize cached result")?,
                        &self.config.version,
                        &response_metadata,
                        execution_time,
                    )
                    .context("Failed to log cached execution")?;
            }

            if self.logging_enabled {
                // Track analytics for cache hit. Analytics is initialized lazily
                // so constructing an LLMProgram never creates its database.
                let program_name = std::path::Path::new(&self.program_path)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("unknown");
                let input_params = self.analytics_input_params(&input_value)?;

                self.with_analytics(|analytics| {
                    analytics.track_llm_call(
                        program_name,
                        &self.config.model.name,
                        None,
                        None,
                        None,
                        execution_time_ms,
                        true,
                        "unknown",
                    )?;

                    analytics.track_program_usage(
                        program_name,
                        execution_time_ms,
                        true,
                        None,
                        "unknown",
                        &input_params,
                    )
                })
                .context("Failed to track cached execution analytics")?;
            }
            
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
        
        // Log the execution when local logging is enabled.
        let execution_time = start_time.elapsed().as_secs_f64();
        let execution_time_ms = (execution_time * 1000.0) as u32;
        let response_metadata = serde_json::json!({
            "cache_hit": cache_hit,
            "usage": response.usage
        });

        if let Some(logger) = &self.logger {
            logger
                .log_execution(
                    &input_value,
                    &response_json,
                    &user_prompt,
                    content,
                    &self.config.version,
                    &response_metadata,
                    execution_time,
                )
                .context("Failed to log execution")?;
        }

        if self.logging_enabled {
            // Track analytics lazily. In redacted mode, input parameters are
            // replaced with an empty value so the analytics database cannot
            // reintroduce the sensitive data omitted from program_logs.
            let program_name = std::path::Path::new(&self.program_path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown");
            let input_params = self.analytics_input_params(&input_value)?;

            self.with_analytics(|analytics| {
                if let Some(usage) = &response.usage {
                    // Track LLM call and token usage
                    analytics.track_llm_call(
                        program_name,
                        &self.config.model.name,
                        Some(usage.prompt_tokens),
                        Some(usage.completion_tokens),
                        Some(usage.total_tokens),
                        execution_time_ms,
                        false,
                        "unknown",
                    )?;

                    // Calculate cost estimate (simplified)
                    // GPT-4 pricing as of 2023: $0.03/1K prompt tokens, $0.06/1K completion tokens
                    let cost_estimate = (usage.prompt_tokens as f64 / 1000.0) * 0.03
                        + (usage.completion_tokens as f64 / 1000.0) * 0.06;

                    analytics.track_token_usage(
                        program_name,
                        &self.config.model.name,
                        usage.prompt_tokens,
                        usage.completion_tokens,
                        usage.total_tokens,
                        "unknown",
                        cost_estimate,
                    )?;
                }

                // Track program usage
                analytics.track_program_usage(
                    program_name,
                    execution_time_ms,
                    true,
                    None,
                    "unknown",
                    &input_params,
                )
            })
            .context("Failed to track execution analytics")?;
        }
        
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
    use std::path::PathBuf;
    use std::sync::OnceLock;

    static ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

    fn temporary_program(database_config: &str) -> (PathBuf, PathBuf) {
        let directory = std::env::temp_dir().join(format!(
            "llmprogram-program-test-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&directory).expect("create temporary program directory");
        let program_path = directory.join("program.yaml");
        let config = format!(
            r#"name: privacy_test
description: Privacy logging test program
model:
  provider: openai
  name: test-model
system_prompt: Test system prompt
input_schema:
  type: object
output_schema:
  type: object
template: |
  {{ value }}
database:
{database_config}
"#
        );
        fs::write(&program_path, config).expect("write temporary program config");
        (directory, program_path)
    }

    #[test]
    fn database_disabled_does_not_create_a_program_or_analytics_database() {
        let (directory, program_path) = temporary_program("  enabled: false\n  log_prompts: true");
        let program = LLMProgram::new_with_options(
            program_path.to_str().unwrap(),
            None,
            None,
            false,
            "redis://localhost:6379",
        )
        .unwrap();

        assert!(!program.logging_enabled);
        assert!(program.logger.is_none());
        assert!(program.analytics_engine.lock().unwrap().is_none());
        assert!(!directory.join("program.db").exists());

        drop(program);
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn environment_override_disables_logging() {
        let _guard = ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
        let previous = env::var_os("LLMPROGRAM_LOG");
        env::set_var("LLMPROGRAM_LOG", "off");

        let (directory, program_path) = temporary_program("  enabled: true\n  log_prompts: true");
        let result = LLMProgram::new_with_options(
            program_path.to_str().unwrap(),
            None,
            None,
            false,
            "redis://localhost:6379",
        );

        match previous {
            Some(value) => env::set_var("LLMPROGRAM_LOG", value),
            None => env::remove_var("LLMPROGRAM_LOG"),
        }

        let program = result.unwrap();
        assert!(!program.logging_enabled);
        assert!(program.logger.is_none());
        assert!(!directory.join("program.db").exists());

        drop(program);
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn analytics_database_is_lazy() {
        let _guard = ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
        let previous = env::var_os("LLMPROGRAM_LOG");
        env::set_var("LLMPROGRAM_LOG", "on");

        let (directory, program_path) = temporary_program("  enabled: true\n  log_prompts: false");
        let result = LLMProgram::new_with_options(
            program_path.to_str().unwrap(),
            None,
            None,
            false,
            "redis://localhost:6379",
        );

        match previous {
            Some(value) => env::set_var("LLMPROGRAM_LOG", value),
            None => env::remove_var("LLMPROGRAM_LOG"),
        }

        let program = result.unwrap();

        assert!(program.logging_enabled);
        assert!(program.logger.is_some());
        assert!(directory.join("program.db").exists());
        assert!(program.analytics_engine.lock().unwrap().is_none());

        drop(program);
        std::fs::remove_dir_all(directory).unwrap();
    }
}
