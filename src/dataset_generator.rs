use rusqlite::Connection;
use std::fs::File;
use std::io::{BufWriter, Write};
use anyhow::Result;

/// Generate an instruction dataset for LLM fine-tuning from a SQLite log file.
/// 
/// # Arguments
/// 
/// * `database_path` - The path to the SQLite database file
/// * `output_path` - The path to write the generated dataset to
/// 
/// # Returns
/// 
/// * `Result<()>` - Ok if successful, Err if there was an error
pub fn generate_dataset(database_path: &str, output_path: &str) -> Result<()> {
    // Open the database
    let conn = Connection::open(database_path)?;
    
    // Query the program logs
    let mut stmt = conn.prepare("SELECT llm_input, llm_output FROM program_logs")?;
    let rows = stmt.query_map([], |row| {
        let llm_input: Option<String> = row.get(0)?;
        let llm_output: Option<String> = row.get(1)?;
        Ok((llm_input, llm_output))
    })?;
    
    // Create the output file
    let file = File::create(output_path)?;
    let mut writer = BufWriter::new(file);
    
    // Process each row and write to the output file
    for row in rows {
        let (Some(llm_input), Some(llm_output)) = row? else {
            // Redacted logs intentionally cannot be used to build a prompt
            // dataset. Skip them instead of failing the whole export.
            continue;
        };
        
        // Create a JSON object with instruction and output
        let dataset_entry = serde_json::json!({
            "instruction": llm_input,
            "output": llm_output
        });
        
        // Write to file as JSONL (JSON Lines format)
        writeln!(writer, "{}", dataset_entry)?;
    }
    
    // Flush the writer to ensure all data is written
    writer.flush()?;
    
    println!("Dataset generated and saved to {}", output_path);
    
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn redacted_rows_are_skipped_during_dataset_export() {
        let directory = std::env::temp_dir().join(format!(
            "llmprogram-dataset-test-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir_all(&directory).unwrap();
        let database_path = directory.join("program.db");
        let output_path = directory.join("dataset.jsonl");

        let connection = Connection::open(&database_path).unwrap();
        connection
            .execute(
                "CREATE TABLE program_logs (
                    llm_input TEXT,
                    llm_output TEXT
                )",
                [],
            )
            .unwrap();
        connection
            .execute(
                "INSERT INTO program_logs (llm_input, llm_output) VALUES (NULL, NULL)",
                [],
            )
            .unwrap();
        connection
            .execute(
                "INSERT INTO program_logs (llm_input, llm_output) VALUES (?1, ?2)",
                ["prompt", "response"],
            )
            .unwrap();
        drop(connection);

        generate_dataset(
            database_path.to_str().unwrap(),
            output_path.to_str().unwrap(),
        )
        .unwrap();

        let output = fs::read_to_string(&output_path).unwrap();
        assert_eq!(output.lines().count(), 1);
        assert!(output.contains(r#""instruction":"prompt""#));
        assert!(output.contains(r#""output":"response""#));

        fs::remove_dir_all(directory).unwrap();
    }
}
