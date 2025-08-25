use llmprogram::LLMProgram;
use std::collections::HashMap;
use serde_json::Value;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create and run the sentiment analysis program with batch processing
    let program = LLMProgram::new("examples/sentiment_analysis.yaml")?;
    
    // Create a vector of inputs for batch processing
    let inputs_list = vec![
        {
            let mut inputs = HashMap::new();
            inputs.insert("text".to_string(), Value::String("I love this new product! It is amazing.".to_string()));
            inputs
        },
        {
            let mut inputs = HashMap::new();
            inputs.insert("text".to_string(), Value::String("This product is terrible. I hate it.".to_string()));
            inputs
        },
        {
            let mut inputs = HashMap::new();
            inputs.insert("text".to_string(), Value::String("The product is okay, nothing special.".to_string()));
            inputs
        }
    ];
    
    println!("Running batch processing with {} inputs...", inputs_list.len());
    let results = program.batch_process(&inputs_list).await?;
    
    for (i, result) in results.iter().enumerate() {
        println!("Result {}: {}", i + 1, serde_json::to_string_pretty(result)?);
    }
    
    Ok(())
}