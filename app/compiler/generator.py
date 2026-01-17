"""
Prompt Generator - Creates the initial prompt from a task specification.

This component uses an LLM to generate a prompt based on the task spec.
It's the first step in our compilation process.
"""

import os
from pathlib import Path

from app.llm import get_llm, invoke_llm
from app.schemas import TaskSpec


def load_prompt_template(template_name: str) -> str:
    """Load a prompt template from the prompts directory."""
    template_path = Path(__file__).parent.parent / "prompts" / template_name
    return template_path.read_text().strip()


def generate_initial_prompt(task_spec: TaskSpec) -> str:
    """
    Generate the initial prompt from a task specification.
    
    This uses an LLM (the "meta-prompt") to create a prompt for the actual task.
    It's like asking an expert: "Given this task, what prompt should I use?"
    
    Args:
        task_spec: The task specification
    
    Returns:
        The generated prompt text
    """
    # Load templates
    generator_system = load_prompt_template("generator_system.txt")
    task_wrapper = load_prompt_template("task_wrapper.txt")
    
    # Format the task wrapper with task spec details
    constraints_text = "\n".join(f"- {c}" for c in task_spec.constraints)
    schema_text = "\n".join(f"- {field}: {type_hint}" for field, type_hint in task_spec.output_schema.items())
    
    user_prompt = task_wrapper.format(
        task_name=task_spec.task_name,
        description=task_spec.description,
        constraints=constraints_text,
        schema=schema_text,
    )
    
    # Get LLM instance
    llm = get_llm(temperature=0.7)  # Slightly creative for generation
    
    # Invoke the LLM to generate the prompt
    generated_prompt = invoke_llm(
        llm=llm,
        system_prompt=generator_system,
        user_prompt=user_prompt,
    )
    
    prompt = generated_prompt.strip()
    
    # Ensure the prompt has a clear placeholder for incident logs
    # If the LLM didn't include one, add it at the end
    if "[INSERT INCIDENT LOGS HERE]" not in prompt and "[INSERT INCIDENT LOG HERE]" not in prompt and "{incident_logs}" not in prompt:
        prompt += "\n\n## Incident Logs\n\n{incident_logs}"
    
    return prompt


def generate_alternative_prompt(task_spec: TaskSpec) -> str:
    """
    Generate an alternative prompt using a different strategy.
    
    This is used when the initial prompt performs poorly (score < 0.5).
    Uses a more structured, template-based approach with explicit examples.
    
    Strategy differences:
    - More explicit instructions
    - Includes concrete examples
    - Uses structured format
    - Lower temperature for consistency
    
    Args:
        task_spec: The task specification
    
    Returns:
        An alternative prompt text
    """
    # Load templates
    generator_system = load_prompt_template("generator_system.txt")
    
    # Create a more structured, explicit prompt template
    constraints_text = "\n".join(f"- {c}" for c in task_spec.constraints)
    schema_text = "\n".join(f"- {field}: {type_hint}" for field, type_hint in task_spec.output_schema.items())
    
    # Alternative approach: More explicit, example-driven
    user_prompt = f"""Create a highly structured prompt for the following task:

Task: {task_spec.task_name}
Description: {task_spec.description}

Requirements:
{constraints_text}

Output Schema:
{schema_text}

Generate a prompt that:
1. Is extremely explicit about the JSON format required
2. Includes a complete example of valid output
3. Uses clear, direct language
4. Emphasizes that output MUST be valid JSON (no markdown)
5. Provides step-by-step instructions

The prompt should be more structured and example-driven than a typical prompt."""
    
    # Get LLM instance with lower temperature for more consistent structure
    llm = get_llm(temperature=0.3)  # Lower temperature for more structure
    
    # Invoke the LLM to generate the alternative prompt
    generated_prompt = invoke_llm(
        llm=llm,
        system_prompt=generator_system,
        user_prompt=user_prompt,
    )
    
    prompt = generated_prompt.strip()
    
    # Ensure placeholder
    if "[INSERT INCIDENT LOGS HERE]" not in prompt and "[INSERT INCIDENT LOG HERE]" not in prompt and "{incident_logs}" not in prompt:
        prompt += "\n\n## Incident Logs\n\n{incident_logs}"
    
    return prompt
