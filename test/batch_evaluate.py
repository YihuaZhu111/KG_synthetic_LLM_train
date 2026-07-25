#!/usr/bin/env python3
"""
Script for batch evaluating model performance.

This script lets you provide multiple test files at once and runs evaluation
sequentially. It supports interactive file selection and batch testing.

Usage:
1. Interactive selection:
   python batch_evaluate.py

2. Directly specify files:
   python batch_evaluate.py --files file1.txt file2.txt file3.txt

3. Use a config file:
   python test/batch_evaluate.py --config test/batch_config_example.json
   python test/batch_evaluate.py --out_dir out --config test/batch_config_example_no_ft.json

Features:
- Auto-discover test files
- Interactive file selection
- Batch test execution
- Progress tracking
- Result aggregation
- Error recovery mechanism
"""


import os
import sys
import json
import argparse
import datetime
import glob
from pathlib import Path

# Add parent directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import the original evaluation module
import evaluate_model

class BatchEvaluator:
    def __init__(self):
        self.data_dir = "data/kg_data"
        self.results = []
        self.failed_tests = []
        
    def discover_test_files(self):
        """Automatically discover all available test files"""
        test_files = []
        
        # Search all .txt test files
        patterns = [
            f"{self.data_dir}/**/*.txt",
            f"{self.data_dir}/*.txt"
        ]
        
        for pattern in patterns:
            files = glob.glob(pattern, recursive=True)
            for file in files:
                # Filter out training data files; keep only test/eval files
                if any(keyword in os.path.basename(file).lower() for keyword in 
                      ['qa_', 'test_', 'eval_', 'completion', 'inversion', 'symmetry']):
                    test_files.append(file)
        
        # Deduplicate and sort
        test_files = sorted(list(set(test_files)))
        return test_files
    
    def display_files(self, files):
        """Show file list for user selection"""
        print("\nDiscovered test files:")
        print("=" * 80)
        
        for i, file in enumerate(files, 1):
            # Get file size
            try:
                size = os.path.getsize(file)
                size_str = f"{size:,} bytes"
            except:
                size_str = "Unknown size"
            
            # Get relative path for display
            rel_path = os.path.relpath(file, ".")
            print(f"{i:2d}. {rel_path}")
            print(f"    Size: {size_str}")
            
            # Try to read first few lines to show file preview
            try:
                with open(file, 'r', encoding='utf-8') as f:
                    lines = f.readlines()[:2]  # Read the first two lines
                    if lines:
                        preview = lines[0].strip()[:60]  # Show first 60 characters
                        if len(lines[0].strip()) > 60:
                            preview += "..."
                        print(f"    Preview: {preview}")
            except:
                pass
            print()
    
    def interactive_file_selection(self):
        """Interactive file selection"""
        files = self.discover_test_files()
        
        if not files:
            print("No test files found!")
            return []
        
        self.display_files(files)
        
        print("Select files to test:")
        print("- Enter file numbers (e.g., 1,3,5-7,10)")
        print("- Enter 'all' to select all files")
        print("- Enter 'q' to quit")
        
        while True:
            choice = input("\nEnter your selection: ").strip()
            
            if choice.lower() == 'q':
                return []
            
            if choice.lower() == 'all':
                return files
            
            try:
                selected_files = []
                parts = choice.split(',')
                
                for part in parts:
                    part = part.strip()
                    if '-' in part:
                        # Handle a range (e.g., 5-7)
                        start, end = map(int, part.split('-'))
                        for i in range(start, end + 1):
                            if 1 <= i <= len(files):
                                selected_files.append(files[i-1])
                    else:
                        # Handle a single number
                        i = int(part)
                        if 1 <= i <= len(files):
                            selected_files.append(files[i-1])
                
                if selected_files:
                    print(f"\nSelected {len(selected_files)} files:")
                    for file in selected_files:
                        print(f"  - {os.path.relpath(file, '.')}")
                    
                    confirm = input("\nStart batch testing? (y/n): ").strip().lower()
                    if confirm == 'y':
                        return selected_files
                else:
                    print("No valid files selected, please try again.")
                    
            except ValueError:
                print("Invalid input format, please try again.")
    
    def load_config(self, config_file):
        """Load test parameters from a config file"""
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                config = json.load(f)
            return config
        except Exception as e:
            print(f"Failed to load config file: {e}")
            return {}
    
    def save_batch_results(self, results, output_dir="batch_evaluation_results"):
        """Save batch test results"""
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save detailed results
        results_file = os.path.join(output_dir, f"batch_results_{timestamp}.json")
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        # Save summary report
        summary_file = os.path.join(output_dir, f"batch_summary_{timestamp}.txt")
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("Batch evaluation summary\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Evaluation time: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total test files: {len(results)}\n")
            
            if results:
                total_questions = sum(r.get('total_questions', 0) for r in results)
                total_correct = sum(r.get('correct_answers', 0) for r in results)
                overall_accuracy = total_correct / total_questions * 100 if total_questions > 0 else 0
                
                f.write(f"Total questions: {total_questions}\n")
                f.write(f"Total correct: {total_correct}\n")
                f.write(f"Overall accuracy: {overall_accuracy:.2f}%\n\n")
            
            f.write("Detailed results:\n")
            f.write("-" * 50 + "\n")
            
            for i, result in enumerate(results, 1):
                f.write(f"\n{i}. {os.path.basename(result['test_file'])}\n")
                if result['status'] == 'success':
                    f.write(f"   Status: success\n")
                    f.write(f"   Accuracy: {result['accuracy']:.2f}%\n")
                    f.write(f"   Correct/Total: {result['correct_answers']}/{result['total_questions']}\n")
                    f.write(f"   Duration: {result['duration']:.1f}s\n")
                else:
                    f.write(f"   Status: failed\n")
                    f.write(f"   Error: {result.get('error', 'Unknown error')}\n")
        
        return results_file, summary_file
    
    def run_batch_evaluation(self, test_files, **kwargs):
        """Run batch evaluation"""
        print(f"\nStarting batch evaluation for {len(test_files)} files...")
        print("=" * 80)
        
        results = []
        
        for i, test_file in enumerate(test_files, 1):
            print(f"\n[{i}/{len(test_files)}] Testing: {os.path.basename(test_file)}")
            print("-" * 60)
            
            start_time = datetime.datetime.now()
            
            try:
                # Run evaluation for a single file
                accuracy, correct, total = evaluate_model.evaluate_model(
                    test_file=test_file,
                    num_questions=kwargs.get('num_questions'),
                    max_new_tokens=kwargs.get('max_new_tokens', 500),
                    temperature=kwargs.get('temperature', 0.8),
                    top_k=kwargs.get('top_k', 100),
                    init_from=kwargs.get('init_from', 'resume'),
                    out_dir=kwargs.get('out_dir', 'out'),
                    device=kwargs.get('device', 'cuda'),
                    dtype=kwargs.get('dtype', 'bfloat16')
                )
                
                end_time = datetime.datetime.now()
                duration = (end_time - start_time).total_seconds()
                
                result = {
                    'test_file': test_file,
                    'status': 'success',
                    'accuracy': accuracy,
                    'correct_answers': correct,
                    'total_questions': total,
                    'duration': duration,
                    'start_time': start_time.isoformat(),
                    'end_time': end_time.isoformat(),
                    'parameters': kwargs
                }
                
                results.append(result)
                
                print(f"✓ Done! Accuracy: {accuracy:.2f}% ({correct}/{total})")
                
            except Exception as e:
                end_time = datetime.datetime.now()
                duration = (end_time - start_time).total_seconds()
                
                result = {
                    'test_file': test_file,
                    'status': 'failed',
                    'error': str(e),
                    'duration': duration,
                    'start_time': start_time.isoformat(),
                    'end_time': end_time.isoformat(),
                    'parameters': kwargs
                }
                
                results.append(result)
                self.failed_tests.append(test_file)
                
                print(f"✗ Failed! Error: {e}")
                
                # Ask whether to continue
                if i < len(test_files):
                    continue_choice = input("\nContinue to next file? (y/n): ").strip().lower()
                    if continue_choice != 'y':
                        print("Batch testing aborted.")
                        break
        
        # Save results
        results_file, summary_file = self.save_batch_results(results)
        
        # Display final summary
        print("\n" + "=" * 80)
        print("Batch evaluation complete!")
        print(f"Successful tests: {len([r for r in results if r['status'] == 'success'])}")
        print(f"Failed tests: {len([r for r in results if r['status'] == 'failed'])}")
        
        if results:
            successful_results = [r for r in results if r['status'] == 'success']
            if successful_results:
                total_questions = sum(r['total_questions'] for r in successful_results)
                total_correct = sum(r['correct_answers'] for r in successful_results)
                overall_accuracy = total_correct / total_questions * 100 if total_questions > 0 else 0
                
                print(f"Overall accuracy: {overall_accuracy:.2f}% ({total_correct}/{total_questions})")
        
        print(f"\nDetailed results saved to:")
        print(f"  - {results_file}")
        print(f"  - {summary_file}")
        
        return results

def create_sample_config():
    """Create a sample config file"""
    config = {
        "test_files": [
            "data/kg_data/synthetic_data_forward_2000+500x10_20250917_222247/qa_completion_people_500x_template_10.txt",
            "data/kg_data/synthetic_data_forward_2000+500x10_20250917_222247/qa_completion_job_500x_template_10.txt"
        ],
        "parameters": {
            "num_questions": 100,
            "max_new_tokens": 50,
            "temperature": 0.1,
            "top_k": 10,
            "init_from": "resume",
            "out_dir": "out_ft",
            "device": "cuda",
            "dtype": "bfloat16"
        }
    }
    
    with open("batch_config_example.json", 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    
    print("Sample config file created: batch_config_example.json")

def main():
    parser = argparse.ArgumentParser(description='Batch evaluate GPT model performance')
    parser.add_argument('--files', nargs='+', help='Directly specify test file list')
    parser.add_argument('--config', type=str, help='Path to config file')
    parser.add_argument('--create-config', action='store_true', help='Create sample config file')
    
    # Evaluation parameters
    parser.add_argument('--num_questions', type=int, help='Number of questions to test per file')
    parser.add_argument('--max_new_tokens', type=int, default=500, help='Maximum generated tokens')
    parser.add_argument('--temperature', type=float, default=0.8, help='Sampling temperature')
    parser.add_argument('--top_k', type=int, default=100, help='Top-k sampling parameter')
    parser.add_argument('--init_from', type=str, default='resume', help='Model initialization method')
    parser.add_argument('--out_dir', type=str, default='out_ft', help='Model output directory')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    parser.add_argument('--dtype', type=str, default='bfloat16', help='Data type')
    
    args = parser.parse_args()
    
    if args.create_config:
        create_sample_config()
        return
    
    evaluator = BatchEvaluator()
    
    # Determine test file list
    test_files = []
    parameters = {}
    
    if args.config:
        # Load from config file
        config = evaluator.load_config(args.config)
        test_files = config.get('test_files', [])
        parameters = config.get('parameters', {})
        print(f"Loaded {len(test_files)} test files from config")
        
    elif args.files:
        # Use directly specified files
        test_files = args.files
        print(f"Directly specified {len(test_files)} test files")
        
    else:
        # Interactive selection
        test_files = evaluator.interactive_file_selection()
    
    if not test_files:
        print("No test files selected, exiting.")
        return
    
    # Merge command-line arguments
    eval_params = {
        'num_questions': args.num_questions or parameters.get('num_questions'),
        'max_new_tokens': args.max_new_tokens or parameters.get('max_new_tokens', 50),
        'temperature': args.temperature or parameters.get('temperature', 0.1),
        'top_k': args.top_k or parameters.get('top_k', 10),
        'init_from': args.init_from or parameters.get('init_from', 'resume'),
        'out_dir': args.out_dir or parameters.get('out_dir', 'out_ft'),
        'device': args.device or parameters.get('device', 'cuda'),
        'dtype': args.dtype or parameters.get('dtype', 'bfloat16')
    }
    
    # Show test parameters
    print(f"\nTest parameters:")
    for key, value in eval_params.items():
        if value is not None:
            print(f"  {key}: {value}")
    
    # Confirm start
    print(f"\nAbout to start batch testing {len(test_files)} files")
    confirm = input("Start now? (y/n): ").strip().lower()
    if confirm != 'y':
        print("Testing cancelled.")
        return
    
    # Run batch evaluation
    try:
        results = evaluator.run_batch_evaluation(test_files, **eval_params)
        print("\nBatch evaluation completed!")
        
    except KeyboardInterrupt:
        print("\n\nUser interrupted batch testing.")
        
    except Exception as e:
        print(f"\nError during batch evaluation: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
