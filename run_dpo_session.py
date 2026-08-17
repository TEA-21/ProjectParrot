"""
run_dpo_session.py
==================
Executes a single Macro-Session of the RLAIF/DPO training loop:
1. Generates preference dataset (generate_dpo_ollama.py)
2. Trains DPO policy model (train_dpo.py)
3. Evaluates 10-prompt benchmark battery (eval_session.py)
"""

import sys
import argparse
import subprocess

def parse_args():
    parser = argparse.ArgumentParser(description="Run complete DPO macro session")
    parser.add_argument("--session", type=int, default=1, help="Session index")
    parser.add_argument("--steps", type=int, default=350, help="Training steps")
    parser.add_argument("--lr", type=float, default=8e-5, help="Learning rate")
    parser.add_argument("--beta", type=float, default=0.2, help="DPO beta regularization")
    return parser.parse_args()

def main():
    args = parse_args()
    print("=" * 80)
    print(f"  EXECUTING DPO MACRO-SESSION #{args.session} (Steps={args.steps}, LR={args.lr:.2e}, Beta={args.beta})")
    print("=" * 80)

    # 1. Generate Dataset
    print("\n--- [Stage 1] Generating DPO Preference Pairs ---")
    subprocess.run([sys.executable, "generate_dpo_ollama.py"], check=True)

    # 2. Train DPO
    print("\n--- [Stage 2] Running DPO Training Loop ---")
    subprocess.run([
        sys.executable, "train_dpo.py",
        f"--session={args.session}",
        f"--steps={args.steps}",
        f"--lr={args.lr}",
        f"--beta={args.beta}"
    ], check=True)

    # 3. Evaluate Session
    print("\n--- [Stage 3] Running Session Evaluation Battery ---")
    subprocess.run([
        sys.executable, "eval_session.py",
        f"--session={args.session}"
    ], check=True)

    print("\n" + "=" * 80)
    print(f"  DPO MACRO-SESSION #{args.session} FINISHED SUCCESSFULLY")
    print("=" * 80)

if __name__ == "__main__":
    main()
