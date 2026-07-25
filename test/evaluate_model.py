#!/usr/bin/env python3
"""
Evaluation script for model performance.

Usage:
python evaluate_model.py --test_file data/kg_data/synthetic_data_2000+500x10_20250910_190540/qa_completion_500x_template_10.txt --num_questions 100

This script:
1. Reads question-answer pairs from the test file
2. Uses the question as the prompt to generate an answer
3. Checks whether the generated answer contains the expected answer
4. Reports accuracy statistics

python test/evaluate_model.py \
    --test_file data/kg_data/test_qa_in_context_100000/qa_in_context_symmetry_qa_format_forward_300.txt \
    --out_dir out_ft \
    --num_questions 3000

"""


import os
import sys
import pickle
import argparse
import logging
import datetime
from contextlib import nullcontext
import torch
import tiktoken

# Add parent directory to Python path to import model module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import GPTConfig, GPT

def setup_logging(log_filename):
    """Configure logging"""
    # Create logger
    logger = logging.getLogger('evaluation')
    logger.setLevel(logging.INFO)
    
    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Create file handler
    file_handler = logging.FileHandler(log_filename, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    
    # Create console handler (optional)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    
    # Attach handlers to logger
    logger.addHandler(file_handler)
    # logger.addHandler(console_handler)  # Commented to avoid duplicate output
    
    return logger

def load_model(init_from='resume', out_dir='out', device='cuda', dtype='bfloat16', compile_model=False):
    """Load a trained model"""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device_type = 'cuda' if 'cuda' in device else 'cpu'
    ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
    ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

    # Load model
    if init_from == 'resume':
        ckpt_path = os.path.join(out_dir, 'ckpt.pt')
        checkpoint = torch.load(ckpt_path, map_location=device)
        gptconf = GPTConfig(**checkpoint['model_args'])
        model = GPT(gptconf)
        state_dict = checkpoint['model']
        unwanted_prefix = '_orig_mod.'
        for k, v in list(state_dict.items()):
            if k.startswith(unwanted_prefix):
                state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
        model.load_state_dict(state_dict)
    elif init_from.startswith('gpt2'):
        model = GPT.from_pretrained(init_from, dict(dropout=0.0))

    model.eval()
    model.to(device)
    if compile_model:
        model = torch.compile(model)

    # Configure tokenizer
    load_meta = False
    eos_id = None
    if init_from == 'resume' and 'config' in checkpoint and 'dataset' in checkpoint['config']:
        meta_path = os.path.join('data', checkpoint['config']['dataset'], 'meta.pkl')
        load_meta = os.path.exists(meta_path)
    
    if load_meta:
        print(f"Loading meta from {meta_path}...")
        with open(meta_path, 'rb') as f:
            meta = pickle.load(f)
        stoi, itos = meta['stoi'], meta['itos']
        encode = lambda s: [stoi[c] for c in s]
        decode = lambda l: ''.join([itos[i] for i in l])
    else:
        print("No meta.pkl found, assuming GPT-2 encodings...")
        enc = tiktoken.get_encoding("gpt2")
        encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
        decode = lambda l: enc.decode(l)
        eos_id = enc.eot_token

    return model, encode, decode, ctx, device, eos_id

def load_qa_pairs(file_path, num_questions=None):
    """
    Load QA pairs from file with optional random sampling.
    File format: question\nanswer\nblank line\nquestion\nanswer\n...
    
    Args:
        file_path: path to the test file
        num_questions: number of questions to select; if None, return all.
                       If larger than available, return all.
    
    Returns:
        List of selected QA pairs
    """
    import random
    
    qa_pairs = []
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Load all QA pairs
    i = 0
    while i < len(lines):
        # Skip blank lines
        while i < len(lines) and lines[i].strip() == '':
            i += 1
        
        if i >= len(lines):
            break
            
        # Read question
        question = lines[i].strip()
        i += 1
        
        # Read answer
        if i < len(lines):
            answer = lines[i].strip()
            i += 1
            
            if question and answer:
                qa_pairs.append((question, answer))
    
    # Return all if num_questions is None or exceeds total
    if num_questions is None or num_questions >= len(qa_pairs):
        return qa_pairs
    
    # Randomly select requested number
    selected_pairs = random.sample(qa_pairs, num_questions)
    return selected_pairs

def generate_response(model, encode, decode, ctx, device, eos_id, prompt, max_new_tokens=100, temperature=0.8, top_k=100):
    """Generate model response and return details for logging"""
    start_ids = encode(prompt)
    x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]
    
    with torch.no_grad():
        with ctx:
            y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k, eos_id=eos_id)
            tokens = y[0].tolist()
            
            # Truncate at eos token if present
            if eos_id is not None and eos_id in tokens:
                tokens = tokens[:tokens.index(eos_id)]
            
            # Decode full response
            full_response = decode(tokens)
            
            # Remove prompt part; keep generated content
            generated_part = full_response[len(prompt):]
            
            # Return detailed info
            return {
                'full_response': full_response,
                'generated_part': generated_part.strip(),
                'tokens': tokens,
                'prompt': prompt
            }

def evaluate_model(test_file, num_questions=None, max_new_tokens=50, temperature=0.1, top_k=10, 
                  init_from='resume', out_dir='out', device='cuda', dtype='bfloat16'):
    """Evaluate model performance"""
    print("Evaluating model...")
    print(f"Test file: {test_file}")
    if num_questions:
        print(f"Number of questions: {num_questions}")
    
    # Load model
    model, encode, decode, ctx, device, eos_id = load_model(init_from, out_dir, device, dtype)
    
    # Load test data
    qa_pairs = load_qa_pairs(test_file, num_questions)
    
    # Count total questions in file for info display
    with open(test_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    total_questions_in_file = sum(1 for i, line in enumerate(lines) 
                                 if line.strip() and i % 3 == 0)  # Every 3 lines form a QA pair; line 0 is question
    
    if num_questions and num_questions < total_questions_in_file:
        print(f"Total questions in file: {total_questions_in_file}")
        print(f"Randomly selected {len(qa_pairs)} questions for testing")
    else:
        print(f"Loaded all {len(qa_pairs)} QA pairs")
    
    # Create log file
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create logs directory
    logs_dir = "evaluation_logs/{timestamp}"
    os.makedirs(logs_dir, exist_ok=True)
    
    
    # Build descriptive log filename based on test file and parameters
    test_file_name = os.path.splitext(os.path.basename(test_file))[0]
    log_filename = f"eval_{test_file_name}_{timestamp}_q{num_questions or 'all'}_t{temperature}_k{top_k}.log"
    log_filepath = os.path.join(logs_dir, log_filename)
    
    print(f"Logs will be saved to: {log_filepath}")
    
    # Configure logging
    logger = setup_logging(log_filepath)
    
    # Evaluation loop
    correct = 0
    total = len(qa_pairs)
    
    print("\nStarting evaluation...")
    print("=" * 80)
    
    # Log evaluation start
    logger.info("=" * 50 + " Evaluation start " + "=" * 50)
    logger.info(f"Test file: {test_file}")
    logger.info(f"Total questions: {total}")
    logger.info(f"Parameters: max_new_tokens={max_new_tokens}, temperature={temperature}, top_k={top_k}")
    logger.info(f"Model config: init_from={init_from}, device={device}, dtype={dtype}")
    logger.info("=" * 100)
        
    for i, (question, expected_answer) in enumerate(qa_pairs):
        # Generate answer
        response_data = generate_response(
            model, encode, decode, ctx, device, eos_id, 
            question, max_new_tokens, temperature, top_k
        )
        
        full_response = response_data['full_response']
        generated_answer = response_data['generated_part']
        tokens = response_data['tokens']
        
        # Check if expected answer is contained (case-insensitive)
        is_correct = expected_answer.lower() in generated_answer.lower()
        
        if is_correct:
            correct += 1
            status = "✓"
        else:
            status = "✗"
        
        # Current accuracy
        current_accuracy = correct / (i + 1) * 100
        
        # Console output
        print(f"[{i+1:3d}/{total}] {status}")
        print(f"Question: {question}")
        print(f"Expected answer: {expected_answer}")
        print(f"Generated answer: {generated_answer}")
        print(f"Correct: {'Yes' if is_correct else 'No'}")
        print("-" * 80)
        
        # Log detailed information
        logger.info(f"Question [{i+1:3d}/{total}] - {status}")
        logger.info(f"Input question: {question}")
        logger.info(f"Expected answer: {expected_answer}")
        logger.info(f"Full output: {full_response}")
        logger.info(f"Generated part: {generated_answer}")
        logger.info(f"Token sequence: {tokens}")
        logger.info("Comparison:")
        logger.info(f"  Expected (lower): '{expected_answer.lower()}'")
        logger.info(f"  Generated (lower): '{generated_answer.lower()}'")
        logger.info(f"  Contains check: '{expected_answer.lower()}' in '{generated_answer.lower()}' = {expected_answer.lower() in generated_answer.lower()}")
        logger.info(f"Result: {'correct' if is_correct else 'incorrect'}")
        logger.info(f"Current accuracy: {current_accuracy:.2f}% ({correct}/{i+1})")
        logger.info("-" * 80)
    
    # Aggregate results
    accuracy = correct / total * 100
    
    # Log final summary
    logger.info("=" * 50 + " Evaluation finished " + "=" * 50)
    logger.info(f"Total questions: {total}")
    logger.info(f"Correct answers: {correct}")
    logger.info(f"Incorrect answers: {total - correct}")
    logger.info(f"Final accuracy: {accuracy:.2f}%")
    logger.info(f"Evaluation end time: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 100)
    
    # Create log index file
    index_file = os.path.join(logs_dir, "evaluation_index.txt")
    with open(index_file, 'a', encoding='utf-8') as f:
        f.write(f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
                f"{log_filename} | "
                f"Questions: {total} | "
                f"Correct: {correct} | "
                f"Accuracy: {accuracy:.2f}% | "
                f"Test file: {os.path.basename(test_file)} | "
                f"Params: t={temperature}, k={top_k}, tokens={max_new_tokens}\n")
    
    print("\nEvaluation complete!")
    print(f"Total questions: {total}")
    print(f"Correct answers: {correct}")
    print(f"Incorrect answers: {total - correct}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"\nLog file saved: {log_filepath}")
    print(f"Logs directory: {logs_dir}")
    print(f"Index file: {index_file}")
    
    return accuracy, correct, total

def main():
    parser = argparse.ArgumentParser(description='Evaluate GPT model on QA tasks')
    parser.add_argument('--test_file', type=str, required=True, help='Path to test file')
    parser.add_argument('--num_questions', type=int, default=None, help='Number of questions to test (default all)')
    parser.add_argument('--max_new_tokens', type=int, default=500, help='Maximum generated tokens')
    parser.add_argument('--temperature', type=float, default=0.8, help='Sampling temperature')
    parser.add_argument('--top_k', type=int, default=100, help='Top-k sampling parameter')
    parser.add_argument('--init_from', type=str, default='resume', help='Model initialization method')
    parser.add_argument('--out_dir', type=str, default='out', help='Model output directory')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    parser.add_argument('--dtype', type=str, default='bfloat16', help='Data type')
    
    args = parser.parse_args()
    
    # Verify test file exists
    if not os.path.exists(args.test_file):
        print(f"Error: test file {args.test_file} does not exist")
        return
    
    # Run evaluation
    try:
        accuracy, correct, total = evaluate_model(
            test_file=args.test_file,
            num_questions=args.num_questions,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            init_from=args.init_from,
            out_dir=args.out_dir,
            device=args.device,
            dtype=args.dtype
        )

        """
        # Save results
        result_file = f"evaluation_results_{os.path.basename(args.test_file)}.txt"
        with open(result_file, 'w', encoding='utf-8') as f:
            f.write(f"Test file: {args.test_file}\n")
            f.write(f"Questions tested: {total}\n")
            f.write(f"Correct answers: {correct}\n")
            f.write(f"Accuracy: {accuracy:.2f}%\n")
            f.write("Parameters:\n")
            f.write(f"  max_new_tokens: {args.max_new_tokens}\n")
            f.write(f"  temperature: {args.temperature}\n")
            f.write(f"  top_k: {args.top_k}\n")
        
        print(f"\nResults saved to: {result_file}")
        """

    except Exception as e:
        print(f"Error during evaluation: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
