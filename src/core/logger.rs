use anyhow::Result;
use rusqlite::{params, Connection};
use serde_json::Value;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct SQLiteLogger {
    conn: Connection,
    log_prompts: bool,
}

impl SQLiteLogger {
    pub fn new(db_path: &str, log_prompts: bool) -> Result<Self> {
        let conn = Connection::open(db_path)?;
        
        // Create the table if it doesn't exist
        conn.execute(
            "CREATE TABLE IF NOT EXISTS program_logs (
                id TEXT PRIMARY KEY,
                timestamp REAL,
                function_input TEXT,
                function_output TEXT,
                llm_input TEXT,
                llm_output TEXT,
                function_version TEXT,
                response_metadata TEXT,
                execution_time REAL
            )",
            [],
        )?;
        
        Ok(SQLiteLogger { conn, log_prompts })
    }
    
    pub fn log_execution(
        &self,
        function_input: &Value,
        function_output: &Value,
        llm_input: &str,
        llm_output: &str,
        function_version: &str,
        response_metadata: &Value,
        execution_time: f64,
    ) -> Result<()> {
        let id = uuid::Uuid::new_v4().to_string();
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs_f64();

        let (function_input, function_output, llm_input, llm_output) = if self.log_prompts {
            (
                Some(serde_json::to_string(function_input)?),
                Some(serde_json::to_string(function_output)?),
                Some(llm_input.to_string()),
                Some(llm_output.to_string()),
            )
        } else {
            (None, None, None, None)
        };

        self.conn.execute(
            "INSERT INTO program_logs 
            (id, timestamp, function_input, function_output, llm_input, llm_output, 
             function_version, response_metadata, execution_time)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                id,
                timestamp,
                function_input,
                function_output,
                llm_input,
                llm_output,
                function_version,
                serde_json::to_string(response_metadata)?,
                execution_time,
            ],
        )?;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    fn temporary_database_path() -> (PathBuf, PathBuf) {
        let directory = std::env::temp_dir().join(format!(
            "llmprogram-logger-test-{}",
            uuid::Uuid::new_v4()
        ));
        let database = directory.join("program.db");
        fs::create_dir_all(&directory).expect("create temporary logger directory");
        (directory, database)
    }

    #[test]
    fn redacted_logging_keeps_metadata_but_not_prompt_or_function_data() {
        let (directory, database) = temporary_database_path();
        let logger = SQLiteLogger::new(database.to_str().unwrap(), false).unwrap();

        logger
            .log_execution(
                &serde_json::json!({"customer": "private"}),
                &serde_json::json!({"answer": "private"}),
                "private prompt",
                "private response",
                "1.2.3",
                &serde_json::json!({"cache_hit": false}),
                0.25,
            )
            .unwrap();

        let connection = Connection::open(&database).unwrap();
        let row = connection
            .query_row(
                "SELECT function_input, function_output, llm_input, llm_output,
                        function_version, response_metadata, execution_time
                 FROM program_logs",
                [],
                |row| {
                    Ok((
                        row.get::<_, Option<String>>(0)?,
                        row.get::<_, Option<String>>(1)?,
                        row.get::<_, Option<String>>(2)?,
                        row.get::<_, Option<String>>(3)?,
                        row.get::<_, String>(4)?,
                        row.get::<_, String>(5)?,
                        row.get::<_, f64>(6)?,
                    ))
                },
            )
            .unwrap();

        assert_eq!(row.0, None);
        assert_eq!(row.1, None);
        assert_eq!(row.2, None);
        assert_eq!(row.3, None);
        assert_eq!(row.4, "1.2.3");
        assert_eq!(row.5, r#"{"cache_hit":false}"#);
        assert!((row.6 - 0.25).abs() < f64::EPSILON);

        drop(connection);
        drop(logger);
        fs::remove_dir_all(directory).unwrap();
    }
}
