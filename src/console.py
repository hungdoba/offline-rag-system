"""Console interface for the RAG application."""

from src.utils.config import config
from src.core.rag_system import RAGSystem
import os
import sys
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any
import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt, Confirm
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.markdown import Markdown

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


console = Console()
logger = logging.getLogger(__name__)


class RAGConsole:
    """Console interface for the RAG application."""

    def __init__(self):
        self.rag_system = None
        self.session_active = False
        self.commands = {
            'help': self.show_help,
            'load': self.load_document,
            'query': self.query_documents,
            'list': self.list_documents,
            'remove': self.remove_document,
            'clear': self.clear_index,
            'info': self.show_system_info,
            'config': self.show_config,
            'exit': self.exit_session,
            'quit': self.exit_session
        }

    def initialize(self):
        """Initialize the RAG system."""
        try:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console
            ) as progress:
                task = progress.add_task(
                    "Initializing RAG system...", total=None)

                self.rag_system = RAGSystem()

                progress.update(task, description="RAG system initialized ✓")

            return True

        except Exception as e:
            console.print(f"[red]Error initializing RAG system: {e}[/red]")
            logger.error(f"Initialization error: {e}")
            return False

    def run(self):
        """Run the console application."""
        self.show_banner()

        if not self.initialize():
            console.print("[red]Failed to initialize. Exiting.[/red]")
            return

        self.session_active = True
        console.print(
            "[green]RAG system ready! Type 'help' for available commands.[/green]")

        while self.session_active:
            try:
                # Get user input
                user_input = Prompt.ask(
                    "\n[bold cyan]RAG>[/bold cyan]").strip()

                if not user_input:
                    continue

                # Parse command
                parts = user_input.split(None, 1)
                command = parts[0].lower()
                args = parts[1] if len(parts) > 1 else ""

                # Execute command
                if command in self.commands:
                    self.commands[command](args)
                else:
                    # Treat as query if not a command
                    self.query_documents(user_input)

            except KeyboardInterrupt:
                console.print("\n[yellow]Use 'exit' to quit.[/yellow]")
            except EOFError:
                break
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")
                logger.error(f"Console error: {e}")

        self.show_goodbye()

    def show_banner(self):
        """Show application banner."""
        banner = """
    ██████╗  █████╗  ██████╗     ██████╗ ██████╗ ███╗   ██╗███████╗ ██████╗ ██╗     ███████╗
    ██╔══██╗██╔══██╗██╔════╝    ██╔════╝██╔═══██╗████╗  ██║██╔════╝██╔═══██╗██║     ██╔════╝
    ██████╔╝███████║██║  ███╗   ██║     ██║   ██║██╔██╗ ██║███████╗██║   ██║██║     █████╗  
    ██╔══██╗██╔══██║██║   ██║   ██║     ██║   ██║██║╚██╗██║╚════██║██║   ██║██║     ██╔══╝  
    ██║  ██║██║  ██║╚██████╔╝   ╚██████╗╚██████╔╝██║ ╚████║███████║╚██████╔╝███████╗███████╗
    ╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝     ╚═════╝ ╚═════╝ ╚═╝  ╚═══╝╚══════╝ ╚═════╝ ╚══════╝╚══════╝
        """

        console.print(Panel(
            f"[bold blue]{banner}[/bold blue]\n"
            "[bold]Retrieval-Augmented Generation Console Application[/bold]\n"
            "Powered by TinyLlama 1.1B • Offline RAG System",
            title="Welcome",
            border_style="blue"
        ))

    def show_help(self, args: str = ""):
        """Show help information."""
        help_table = Table(title="Available Commands")
        help_table.add_column("Command", style="cyan", no_wrap=True)
        help_table.add_column("Description", style="white")
        help_table.add_column("Example", style="green")

        help_table.add_row("help", "Show this help message", "help")
        help_table.add_row(
            "load <file>", "Load and index a Markdown document", "load docs/readme.md")
        help_table.add_row(
            "query <question>", "Ask a question (or just type your question)", "query What is RAG?")
        help_table.add_row("list", "List all indexed documents", "list")
        help_table.add_row(
            "remove <file>", "Remove a document from index", "remove docs/readme.md")
        help_table.add_row("clear", "Clear all documents from index", "clear")
        help_table.add_row("info", "Show system information", "info")
        help_table.add_row("config", "Show current configuration", "config")
        help_table.add_row("exit/quit", "Exit the application", "exit")

        console.print(help_table)

        console.print("\n[bold yellow]Tips:[/bold yellow]")
        console.print("• You can ask questions directly without using 'query'")
        console.print("• Place your Markdown files in the 'documents/' folder")
        console.print("• Use relative or absolute paths for loading documents")

    def load_document(self, args: str):
        """Load a document into the RAG system."""
        if not args:
            file_path = Prompt.ask("Enter the path to the Markdown file")
        else:
            file_path = args.strip()

        if not file_path:
            console.print("[red]Please provide a file path.[/red]")
            return

        # Convert to absolute path
        path = Path(file_path)
        if not path.is_absolute():
            # Try relative to current directory
            if path.exists():
                file_path = str(path.resolve())
            # Try relative to documents directory
            elif (Path("documents") / path).exists():
                file_path = str((Path("documents") / path).resolve())
            else:
                console.print(f"[red]File not found: {file_path}[/red]")
                return

        # Check if file exists
        if not Path(file_path).exists():
            console.print(f"[red]File not found: {file_path}[/red]")
            return

        # Check if already indexed
        indexed_docs = self.rag_system.list_documents()
        file_path_resolved = str(Path(file_path).resolve())

        overwrite = False
        if file_path_resolved in indexed_docs:
            overwrite = Confirm.ask(f"Document already indexed. Overwrite?")
            if not overwrite:
                console.print("[yellow]Loading cancelled.[/yellow]")
                return

        # Load document
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task(
                f"Loading {Path(file_path).name}...", total=None)

            success = self.rag_system.load_document(
                file_path, overwrite=overwrite)

            if success:
                progress.update(
                    task, description=f"✓ {Path(file_path).name} loaded successfully")
                console.print(
                    f"[green]Document loaded successfully: {Path(file_path).name}[/green]")
            else:
                progress.update(
                    task, description=f"✗ Failed to load {Path(file_path).name}")
                console.print(
                    f"[red]Failed to load document: {Path(file_path).name}[/red]")

    def query_documents(self, args: str):
        """Query the document collection."""
        if not args:
            question = Prompt.ask("Enter your question")
        else:
            question = args.strip()

        if not question:
            console.print("[red]Please provide a question.[/red]")
            return

        # Check if any documents are loaded
        indexed_docs = self.rag_system.list_documents()
        if not indexed_docs:
            console.print(
                "[yellow]No documents loaded. Use 'load <file>' to add documents first.[/yellow]")
            return

        # Process query
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("Processing query...", total=None)

            result = self.rag_system.query(question)

            progress.update(task, description="✓ Query processed")

        # Display result
        self._display_query_result(question, result)

    def _display_query_result(self, question: str, result: Dict[str, Any]):
        """Display query result in a formatted way."""
        # Question
        console.print(f"\n[bold cyan]Question:[/bold cyan] {question}")

        # Answer
        answer = result.get('answer', 'No answer generated.')
        console.print(f"\n[bold green]Answer:[/bold green]")
        console.print(Panel(answer, border_style="green"))

        # Confidence and metadata
        confidence = result.get('confidence', 0.0)
        chunks_used = result.get('retrieved_chunks', 0)

        metadata_table = Table(show_header=False, box=None)
        metadata_table.add_column("Label", style="bold")
        metadata_table.add_column("Value")

        metadata_table.add_row("Confidence:", f"{confidence:.2%}")
        metadata_table.add_row("Chunks used:", str(chunks_used))

        console.print(metadata_table)

        # Sources
        sources = result.get('sources', [])
        if sources:
            console.print(f"\n[bold blue]Sources:[/bold blue]")
            for i, source in enumerate(sources, 1):
                filename = source.get('filename', 'Unknown')
                similarity = source.get('similarity', 0.0)
                section = source.get('section', '')

                source_text = f"{i}. {filename} (similarity: {similarity:.2%})"
                if section:
                    source_text += f" - {section}"

                console.print(f"  {source_text}")

        # Show context if requested
        if config.get('app.show_sources', True):
            show_context = Confirm.ask(
                "\nShow retrieved context?", default=False)
            if show_context:
                context = result.get('context_used', '')
                if context:
                    console.print(
                        f"\n[bold yellow]Retrieved Context:[/bold yellow]")
                    console.print(Panel(context, border_style="yellow"))

    def list_documents(self, args: str = ""):
        """List all indexed documents."""
        indexed_docs = self.rag_system.list_documents()

        if not indexed_docs:
            console.print("[yellow]No documents indexed.[/yellow]")
            return

        doc_table = Table(title=f"Indexed Documents ({len(indexed_docs)})")
        doc_table.add_column("Document", style="cyan")
        doc_table.add_column("Path", style="white")

        for doc_path in indexed_docs:
            filename = Path(doc_path).name
            doc_table.add_row(filename, doc_path)

        console.print(doc_table)

    def remove_document(self, args: str):
        """Remove a document from the index."""
        if not args:
            file_path = Prompt.ask("Enter the path to the document to remove")
        else:
            file_path = args.strip()

        if not file_path:
            console.print("[red]Please provide a file path.[/red]")
            return

        # Convert to absolute path
        path = Path(file_path)
        if not path.is_absolute():
            if (Path("documents") / path).exists():
                file_path = str((Path("documents") / path).resolve())
            else:
                file_path = str(path.resolve())

        # Confirm removal
        if not Confirm.ask(f"Remove {Path(file_path).name} from index?"):
            console.print("[yellow]Removal cancelled.[/yellow]")
            return

        success = self.rag_system.remove_document(file_path)

        if success:
            console.print(
                f"[green]Document removed: {Path(file_path).name}[/green]")
        else:
            console.print(
                f"[red]Failed to remove document or document not found.[/red]")

    def clear_index(self, args: str = ""):
        """Clear all documents from the index."""
        if not Confirm.ask("Clear all documents from index? This cannot be undone."):
            console.print("[yellow]Clear cancelled.[/yellow]")
            return

        success = self.rag_system.clear_index()

        if success:
            console.print("[green]Index cleared successfully.[/green]")
        else:
            console.print("[red]Failed to clear index.[/red]")

    def show_system_info(self, args: str = ""):
        """Show system information."""
        info = self.rag_system.get_system_info()

        info_table = Table(title="System Information")
        info_table.add_column("Component", style="bold cyan")
        info_table.add_column("Details", style="white")

        # Vector store info
        vector_info = info.get('vector_store', {})
        info_table.add_row(
            "Vector Store",
            f"Collection: {vector_info.get('name', 'Unknown')}\n"
            f"Documents: {vector_info.get('count', 0)}\n"
            f"Distance: {vector_info.get('distance_metric', 'Unknown')}"
        )

        # Embedding model info
        embedding_info = info.get('embedding_model', {})
        info_table.add_row(
            "Embedding Model",
            f"Model: {embedding_info.get('model_name', 'Unknown')}\n"
            f"Device: {embedding_info.get('device', 'Unknown')}\n"
            f"Dimensions: {embedding_info.get('embedding_dimension', 'Unknown')}"
        )

        # Language model info
        lm_info = info.get('language_model', {})
        info_table.add_row(
            "Language Model",
            f"Model: {lm_info.get('model_name', 'Unknown')}\n"
            f"Device: {lm_info.get('device', 'Unknown')}\n"
            f"Max Length: {lm_info.get('max_length', 'Unknown')}"
        )

        console.print(info_table)

    def show_config(self, args: str = ""):
        """Show current configuration."""
        console.print("[bold]Current Configuration:[/bold]")

        config_info = {
            "Chunk Size": config.get('document_processing.chunk_size'),
            "Chunk Overlap": config.get('document_processing.chunk_overlap'),
            "Retrieval Top-K": config.get('retrieval.top_k'),
            "Similarity Threshold": config.get('retrieval.similarity_threshold'),
            "Max New Tokens": config.get('generation.max_new_tokens'),
            "Temperature": config.get('models.language_model.temperature'),
            "Show Sources": config.get('app.show_sources')
        }

        config_table = Table()
        config_table.add_column("Setting", style="bold cyan")
        config_table.add_column("Value", style="white")

        for key, value in config_info.items():
            config_table.add_row(key, str(value))

        console.print(config_table)

    def exit_session(self, args: str = ""):
        """Exit the application."""
        self.session_active = False

    def show_goodbye(self):
        """Show goodbye message."""
        console.print(
            "\n[bold blue]Thank you for using RAG Console! Goodbye! 👋[/bold blue]")


def main():
    """Main entry point."""
    try:
        # Setup logging
        log_level = config.get('app.log_level', 'INFO')
        logging.basicConfig(
            level=getattr(logging, log_level.upper()),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )

        # Run console application
        rag_console = RAGConsole()
        rag_console.run()

    except Exception as e:
        console.print(f"[red]Fatal error: {e}[/red]")
        logger.error(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
