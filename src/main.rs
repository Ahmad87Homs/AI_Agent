use std::io::{self, Write};

use ai_agent_rust::agent::Agent;
use ai_agent_rust::cli::{self, Command, Options};
use ai_agent_rust::config::Config;
use ai_agent_rust::ollama::OllamaClient;
use ai_agent_rust::tools::ToolContext;
use anyhow::Result;

#[tokio::main]
async fn main() -> Result<()> {
    match cli::parse_args(std::env::args().skip(1)) {
        Ok(Command::Help) => {
            print!("{}", cli::help_text());
            Ok(())
        }
        Ok(Command::Run(options)) => run(options).await,
        Err(err) => {
            eprintln!("error: {err}\n");
            eprint!("{}", cli::help_text());
            std::process::exit(2);
        }
    }
}

async fn run(options: Options) -> Result<()> {
    let mut config = Config::from_env();
    if let Some(model) = options.model {
        config.model = model;
    }
    if let Some(host) = options.host {
        config.host = host;
    }

    let client = OllamaClient::new(config.host.clone());
    let tools = ToolContext::new(config.workspace.clone());
    let mut agent = Agent::new(
        client,
        config.model.clone(),
        tools,
        config.system_prompt.clone(),
    )
    .with_max_tool_rounds(config.max_tool_rounds);

    if let Some(prompt) = options.prompt {
        let mut stdout = io::stdout();
        agent.send(&prompt, &mut stdout).await?;
        return Ok(());
    }

    println!(
        "Chatting with Ollama at {} (model: {}).",
        config.host, config.model
    );
    println!(
        "Files under {} are available to the tools.",
        config.workspace.display()
    );
    println!("Type /help for commands, /exit to quit.\n");

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    loop {
        print!("> ");
        stdout.flush()?;

        let mut line = String::new();
        if stdin.read_line(&mut line)? == 0 {
            break; // EOF
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }

        match input {
            "/exit" | "/quit" => break,
            "/clear" => {
                agent.reset();
                println!("Conversation cleared.\n");
                continue;
            }
            "/help" => {
                println!("Commands: /clear  reset the conversation, /exit  quit\n");
                continue;
            }
            _ => {}
        }

        if let Err(err) = agent.send(input, &mut stdout).await {
            eprintln!("error: {err:#}");
        }
        println!();
    }

    Ok(())
}
