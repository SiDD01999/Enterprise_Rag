import re
from typing import Any, Dict, List, Optional, Set, Tuple


class PromptTemplateError(Exception):
    """Exception raised when prompt formatting or variable validation fails."""
    pass


class PromptTemplate:
    """Enterprise Prompt Template engine with variable validation and system/user separation.
    
    Principles:
    - Decoupling: Separates prompt wording and guardrails from application logic.
    - Safety: Validates that all required parameters are provided before LLM invocation.
    - Role demarcation: Separates trusted system instructions from untrusted user inputs
      to prevent prompt injection.
    """

    def __init__(
        self,
        user_template: str,
        system_template: Optional[str] = None,
        name: str = "default_template",
    ):
        self.name = name
        self.user_template = user_template
        self.system_template = system_template
        self.required_user_variables = self._extract_variables(user_template)
        self.required_system_variables = (
            self._extract_variables(system_template) if system_template else set()
        )

    @staticmethod
    def _extract_variables(template_str: str) -> Set[str]:
        """Extracts required variable names formatted as {variable_name}."""
        # Find identifiers enclosed in single braces that aren't double escaped {{}}
        pattern = r"(?<!\{)\{([a-zA-Z_][a-zA-Z0-9_]*)\}(?!\})"
        return set(re.findall(pattern, template_str))

    def format(self, **kwargs: Any) -> Tuple[Optional[str], str]:
        """Validates input variables and returns (formatted_system_prompt, formatted_user_prompt)."""
        all_required = self.required_user_variables | self.required_system_variables
        missing = [var for var in all_required if var not in kwargs]
        if missing:
            raise PromptTemplateError(
                f"Missing required template variables for '{self.name}': {', '.join(sorted(missing))}"
            )

        # Format system prompt if present
        formatted_system = None
        if self.system_template:
            formatted_system = self.system_template.format(**kwargs)

        # Format user prompt
        formatted_user = self.user_template.format(**kwargs)

        return formatted_system, formatted_user


# Predefined production prompt templates
SENTIMENT_EXTRACTION_TEMPLATE = PromptTemplate(
    name="sentiment_extraction",
    system_template=(
        "You are an expert enterprise classification engine. Your task is to analyze user feedback "
        "and return strictly valid JSON matching the required schema. Never include markdown code blocks or explanations."
    ),
    user_template=(
        "Analyze the following feedback and produce a structured sentiment report.\n"
        "Feedback text:\n\"\"\"{text}\"\"\"\n\n"
        "Domain context: {domain}"
    ),
)

QA_WITH_CONTEXT_TEMPLATE = PromptTemplate(
    name="qa_with_context",
    system_template=(
        "You are an enterprise knowledge assistant. Answer the user question accurately using "
        "only the provided reference context. Cite source numbers like [1] or [2] after each "
        "factual claim. Only cite numbers present in the context. If the answer cannot be "
        "determined from the context, state 'Information not available in context'."
    ),
    user_template=(
        "Context Information:\n\"\"\"{context}\"\"\"\n\n"
        "Question: {question}"
    ),
)
