"""
Test script to demonstrate streaming functionality.

This shows how streaming works in the runner.
"""

import os
from pathlib import Path

from app.compiler.runner import run_prompt_on_case
from app.schemas import EvalCase

# Check for API key
if not os.getenv("OPENAI_API_KEY"):
    print("⚠️  OPENAI_API_KEY not set. This is a demo of the streaming interface.")
    print("Set OPENAI_API_KEY to see actual streaming.")
    exit(0)

# Load a sample prompt
prompt_path = Path("outputs/runs/run_20260117_210042/final_prompt.txt")
if not prompt_path.exists():
    print("⚠️  No prompt found. Run the compiler first.")
    exit(1)

prompt = prompt_path.read_text()

# Create a test case
test_case = EvalCase(
    id="streaming_demo",
    input="Service checkout started timing out after deploy 1.2.7. 5xx increased to 12%. DB connections saturated.",
)

print("=" * 60)
print("Streaming Demo")
print("=" * 60)
print("\nThis demonstrates streaming LLM responses.\n")
print("You'll see tokens appear as they're generated!\n")

# Run with streaming
result = run_prompt_on_case(
    prompt=prompt,
    case=test_case,
    stream=True,  # Enable streaming
    show_progress=True,  # Show progress
)

print("\n" + "=" * 60)
print("Complete Response:")
print("=" * 60)
print(result.output)
