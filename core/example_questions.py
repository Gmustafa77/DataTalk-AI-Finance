"""Curated example questions shown in the AI Assistant.

Every question uses fields and certified metrics that exist in the approved loan
table (loan type, city, channel, employment type, risk band, loan status, credit
score, disbursed / outstanding amounts, days past due, application date). Selecting
one sends it through the normal AI Assistant workflow, exactly like a typed question.

No Streamlit imports — edit this catalogue without touching UI code.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExampleCategory:
    name: str
    icon: str
    description: str
    questions: tuple[str, ...]


EXAMPLE_CATEGORIES: tuple[ExampleCategory, ...] = (
    ExampleCategory(
        "Performance", "🏆", "Who performs best and who needs attention.",
        (
            "Which loan type has the highest approval rate?",
            "Which city has high disbursed amount but also a high 30+ DPD rate?",
        ),
    ),
    ExampleCategory(
        "Drill-down", "🔎", "Multi-part questions answered step by step.",
        (
            "Which city has the highest number of applications and what is its approval rate?",
            "Which application channel has the highest rejection rate and what is the average credit score of its applicants?",
            "Show me the top 5 cities by outstanding balance.",
        ),
    ),
    ExampleCategory(
        "Trends", "📈", "How volumes move over time.",
        (
            "How many loan applications were received each month?",
            "What is the monthly trend of disbursed amount over the last 12 months?",
        ),
    ),
)

__all__ = ["ExampleCategory", "EXAMPLE_CATEGORIES"]
