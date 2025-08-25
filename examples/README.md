# LLM Program Examples

This directory contains example LLM programs that demonstrate the capabilities of the llmprogram Rust library.

## Available Examples

1. **Sentiment Analysis** (`sentiment_analysis.yaml`)
   - Analyzes the sentiment of a given text
   - Returns a JSON response with sentiment and score

2. **Code Generator** (`code_generator.yaml`)
   - Generates Python code from natural language descriptions
   - Returns the generated code and an explanation

3. **Email Generator** (`email_generator.yaml`)
   - Creates professional emails based on input parameters
   - Returns subject line and email body

## Running Examples

### Using the CLI

```bash
# Set your OpenAI API key
export OPENAI_API_KEY='your-api-key'

# Run sentiment analysis with a single input
cargo run -- run examples/sentiment_analysis.yaml --inputs examples/sentiment_inputs.json

# Run sentiment analysis with batch inputs
cargo run -- run examples/sentiment_analysis.yaml --inputs examples/sentiment_batch_inputs.json

# Run code generator
cargo run -- run examples/code_generator.yaml --inputs examples/code_inputs.json

# Run email generator
cargo run -- run examples/email_generator.yaml --inputs examples/email_inputs.json

# View analytics
cargo run -- analytics

# Generate a new program
cargo run -- generate-yaml "Create a program that summarizes long texts" --output summary_program.yaml

# Generate a dataset for fine-tuning
cargo run -- generate-dataset sentiment_analysis.db dataset.jsonl
```

### Using the Library Programmatically

You can also use the llmprogram library directly in your Rust code:

```rust
use llmprogram::LLMProgram;
use std::collections::HashMap;
use serde_json::Value;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create and run the sentiment analysis program
    let program = LLMProgram::new("examples/sentiment_analysis.yaml")?;
    
    let mut inputs = HashMap::new();
    inputs.insert("text".to_string(), Value::String("I love this new product! It is amazing.".to_string()));
    
    let result = program.run(&inputs).await?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    
    Ok(())
}
```

## Input Files

- `sentiment_inputs.json` - Single input for sentiment analysis
- `sentiment_batch_inputs.json` - Multiple inputs for batch processing
- `code_inputs.json` - Input for code generation
- `email_inputs.json` - Input for email generation

## Output

The programs will return structured JSON responses that can be easily parsed and used in your applications.