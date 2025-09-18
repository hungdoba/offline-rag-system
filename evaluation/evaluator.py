"""RAGAS evaluation framework for the RAG system."""

import json
import logging
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

try:
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall
    )
    from datasets import Dataset
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False
    print("RAGAS not available. Install with: pip install ragas")

logger = logging.getLogger(__name__)


class RAGEvaluator:
    """Evaluator for RAG system using RAGAS metrics."""

    def __init__(self, rag_system, output_dir: str = "evaluation/results"):
        self.rag_system = rag_system
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if not RAGAS_AVAILABLE:
            logger.warning("RAGAS not available. Evaluation will be limited.")

        # Test questions for evaluation
        self.test_questions = [
            "What is RAG and how does it work?",
            "What are the benefits of using RAG?",
            "What technical components are used in this RAG system?",
            "How do you get started with this RAG system?",
            "What is the role of the vector database?",
            "Which language model is used for generation?",
            "What embedding model is recommended?",
            "How does semantic search work in RAG?",
            "What are the steps in the RAG process?",
            "Why is RAG better than standard language models?"
        ]

    def generate_test_dataset(
        self,
        questions: Optional[List[str]] = None,
        save_results: bool = True
    ) -> List[Dict[str, Any]]:
        """Generate test dataset by querying the RAG system."""

        questions = questions or self.test_questions
        test_data = []

        logger.info(
            f"Generating test dataset with {len(questions)} questions...")

        for i, question in enumerate(questions, 1):
            logger.info(
                f"Processing question {i}/{len(questions)}: {question[:50]}...")

            try:
                # Query the RAG system
                result = self.rag_system.query(question)

                # Extract context from retrieved documents
                context = result.get('context_used', '')
                answer = result.get('answer', '')
                sources = result.get('sources', [])

                # Create test entry
                test_entry = {
                    'question': question,
                    'answer': answer,
                    'contexts': [context] if context else [],
                    'ground_truth': '',  # Would need manual annotation
                    'confidence': result.get('confidence', 0.0),
                    'retrieved_chunks': result.get('retrieved_chunks', 0),
                    'sources': sources
                }

                test_data.append(test_entry)

            except Exception as e:
                logger.error(f"Error processing question '{question}': {e}")
                continue

        if save_results:
            self._save_test_dataset(test_data)

        return test_data

    def evaluate_system(
        self,
        test_data: Optional[List[Dict[str, Any]]] = None,
        save_results: bool = True
    ) -> Dict[str, Any]:
        """Evaluate the RAG system using RAGAS metrics."""

        if not RAGAS_AVAILABLE:
            logger.error("RAGAS not available for evaluation")
            return self._basic_evaluation(test_data)

        # Generate test data if not provided
        if test_data is None:
            test_data = self.generate_test_dataset(save_results=False)

        if not test_data:
            logger.error("No test data available for evaluation")
            return {}

        try:
            # Prepare data for RAGAS
            eval_data = []
            for entry in test_data:
                if entry['answer'] and entry['contexts']:
                    eval_data.append({
                        'question': entry['question'],
                        'answer': entry['answer'],
                        'contexts': entry['contexts'],
                        # Use answer as ground truth if not available
                        'ground_truth': entry.get('ground_truth', entry['answer'])
                    })

            if not eval_data:
                logger.error("No valid evaluation data available")
                return {}

            # Create RAGAS dataset
            dataset = Dataset.from_list(eval_data)

            # Define metrics to evaluate
            metrics = [
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall
            ]

            logger.info("Running RAGAS evaluation...")

            # Run evaluation
            result = evaluate(
                dataset=dataset,
                metrics=metrics
            )

            # Extract scores
            evaluation_results = {
                'timestamp': datetime.now().isoformat(),
                'num_questions': len(eval_data),
                'metrics': {
                    'faithfulness': float(result['faithfulness']),
                    'answer_relevancy': float(result['answer_relevancy']),
                    'context_precision': float(result['context_precision']),
                    'context_recall': float(result['context_recall'])
                },
                'overall_score': self._calculate_overall_score(result),
                'test_data': test_data
            }

            if save_results:
                self._save_evaluation_results(evaluation_results)

            logger.info("RAGAS evaluation completed successfully")
            return evaluation_results

        except Exception as e:
            logger.error(f"Error during RAGAS evaluation: {e}")
            return self._basic_evaluation(test_data)

    def _basic_evaluation(self, test_data: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Basic evaluation when RAGAS is not available."""

        if test_data is None:
            test_data = self.generate_test_dataset(save_results=False)

        if not test_data:
            return {}

        # Calculate basic metrics
        total_questions = len(test_data)
        answered_questions = sum(1 for entry in test_data if entry['answer'])
        avg_confidence = sum(entry['confidence']
                             for entry in test_data) / total_questions
        avg_chunks_used = sum(entry['retrieved_chunks']
                              for entry in test_data) / total_questions

        # Response length analysis
        answer_lengths = [len(entry['answer'])
                          for entry in test_data if entry['answer']]
        avg_answer_length = sum(answer_lengths) / \
            len(answer_lengths) if answer_lengths else 0

        basic_results = {
            'timestamp': datetime.now().isoformat(),
            'num_questions': total_questions,
            'basic_metrics': {
                'answer_rate': answered_questions / total_questions,
                'avg_confidence': avg_confidence,
                'avg_chunks_used': avg_chunks_used,
                'avg_answer_length': avg_answer_length
            },
            'test_data': test_data
        }

        logger.info("Basic evaluation completed")
        return basic_results

    def _calculate_overall_score(self, ragas_result: Dict[str, Any]) -> float:
        """Calculate overall score from RAGAS metrics."""
        metrics = ['faithfulness', 'answer_relevancy',
                   'context_precision', 'context_recall']
        scores = [float(ragas_result.get(metric, 0)) for metric in metrics]
        return sum(scores) / len(scores)

    def _save_test_dataset(self, test_data: List[Dict[str, Any]]) -> None:
        """Save test dataset to file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = self.output_dir / f"test_dataset_{timestamp}.json"

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(test_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Test dataset saved to {filename}")

    def _save_evaluation_results(self, results: Dict[str, Any]) -> None:
        """Save evaluation results to file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save JSON results
        json_filename = self.output_dir / \
            f"evaluation_results_{timestamp}.json"
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        # Save CSV summary
        if 'metrics' in results:
            csv_data = []
            for metric, score in results['metrics'].items():
                csv_data.append({
                    'timestamp': results['timestamp'],
                    'metric': metric,
                    'score': score
                })

            df = pd.DataFrame(csv_data)
            csv_filename = self.output_dir / \
                f"evaluation_summary_{timestamp}.csv"
            df.to_csv(csv_filename, index=False)

            logger.info(
                f"Evaluation results saved to {json_filename} and {csv_filename}")

    def print_evaluation_summary(self, results: Dict[str, Any]) -> None:
        """Print evaluation summary to console."""
        print("\n" + "="*50)
        print("RAG SYSTEM EVALUATION RESULTS")
        print("="*50)

        print(f"Timestamp: {results.get('timestamp', 'Unknown')}")
        print(f"Questions Evaluated: {results.get('num_questions', 0)}")

        if 'metrics' in results:
            print("\nRAGAS Metrics:")
            print("-" * 30)
            for metric, score in results['metrics'].items():
                status = "✓" if score >= 0.7 else "⚠️" if score >= 0.5 else "❌"
                print(f"{metric:20}: {score:.3f} {status}")

            overall = results.get('overall_score', 0)
            print(f"\nOverall Score: {overall:.3f}")

        elif 'basic_metrics' in results:
            print("\nBasic Metrics:")
            print("-" * 30)
            for metric, score in results['basic_metrics'].items():
                print(f"{metric:20}: {score:.3f}")

        print("="*50)

    def run_full_evaluation(self, custom_questions: Optional[List[str]] = None) -> Dict[str, Any]:
        """Run complete evaluation pipeline."""
        logger.info("Starting full RAG system evaluation...")

        # Check if system has indexed documents
        indexed_docs = self.rag_system.list_documents()
        if not indexed_docs:
            logger.error("No documents indexed. Cannot run evaluation.")
            return {}

        logger.info(
            f"Evaluating system with {len(indexed_docs)} indexed documents")

        # Generate test data
        questions = custom_questions or self.test_questions
        test_data = self.generate_test_dataset(questions)

        # Run evaluation
        results = self.evaluate_system(test_data)

        # Print summary
        self.print_evaluation_summary(results)

        return results
